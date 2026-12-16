# Arquitetura do Sistema — CardioCraft

## Visão Geral do Pipeline (5 Estágios)

O fluxo de inferência foi desenhado para proteger a qualidade diagnóstica, a privacidade do paciente (LGPD) e evitar *shortcut learning* (modelo lendo texto impresso no papel de ECG em vez das ondas).

```mermaid
flowchart TD
  usuario["Usuário / Médico"] --> app["App Web (CardioCraft UI)"]
  app -->|"Upload / Câmera"| api["API FastAPI"]
  api --> qc["1. Controle de Qualidade<br/>(nitidez, resolução, grade 12-lead)"]
  qc -->|"rejeitada"| reject["Feedback acionável:<br/>refazer foto"]
  qc -->|"aprovada"| pii["2. Redação de PII e Laudo Impresso<br/>(crop/mask cabeçalho — LGPD + anti-atalho)"]
  pii --> prep["3. Normalização Geométrica e de Contraste<br/>(perspectiva, CLAHE, segmentação de derivações)"]
  prep --> modelo["4. Modelo Multi-Rótulo + Calibração<br/>(PyTorch → ONNX + Temperature Scaling)"]
  modelo --> xai["5. Explicabilidade por Derivação<br/>(Grad-CAM++ / Score-CAM + resumo clínico)"]
  modelo --> monitor["Monitoramento em Produção<br/>(drift, taxa de rejeição, latência)"]
  xai --> api
  api -->|"JSON: classes calibradas + VPP/VPN + heatmap"| app
  api -->|"imagem já anonimizada + auditoria"| db[("PostgreSQL")]
```

---

## Detalhamento dos Estágios

### Estágio 1 — Controle de Qualidade (`src/preprocessing/quality.py`)
Antes de qualquer inferência, a imagem é avaliada por critérios objetivos:
- **Nitidez:** variância do Laplaciano (rejeita fotos tremidas ou fora de foco).
- **Resolução mínima:** garante legibilidade das ondas P, QRS e segmento ST.
- **Enquadramento e iluminação:** detecta cortes abruptos, superexposição ou sombras fortes sobre o traçado.
- **Presença de grade / 12 derivações:** confirma que a imagem contém um ECG válido.
- **Saída:** aprovação com score de qualidade ou rejeição imediata com motivo acionável (*"foto tremida, apoie o celular e tente novamente"*).

### Estágio 2 — Redação de PII e Laudo Impresso (`src/preprocessing/redaction.py`)
> **Requisito crítico de segurança e LGPD:** ECGs impressos em papel trazem no topo o nome do paciente, prontuário, data de nascimento e o laudo automático do eletrocardiógrafo.

- Remove/mascara automaticamente regiões de cabeçalho e blocos de texto clínico (detecção de região de grade vs. cabeçalho + OCR/mascaramento de texto).
- Garante que **nenhuma imagem com PII** seja salva no banco de dados ou armazenada em disco.
- Impede que o modelo neural trapaceie lendo palavras como *"INFARCT"* ou *"AFIB"* impressas no papel.

### Estágio 3 — Normalização Geométrica e de Contraste (`src/preprocessing/`)
- Correção de perspectiva e rotação com base nas linhas da grade milimetrada (OpenCV).
- Normalização de iluminação e contraste (CLAHE / remoção de fundo amarelado ou sombreado).
- Suporte a múltiplos layouts de impressão (3×4 + tira de ritmo, 6×2, 12×1) e segmentação opcional das 12 derivações.

### Estágio 4 — Modelagem Multi-Rótulo e Calibração (`src/models/`, `src/training/`)
Comparação estruturada entre duas famílias de arquitetura (inspirado no **PhysioNet Challenge 2024**):
1. **Abordagem A (Baseline 2D Direta):** `ConvNeXt` / `EfficientNetV2` / `ResNet-50` / `ViT` sobre a imagem normalizada (saída multi-rótulo com `sigmoid` + BCE ponderada por classe).
2. **Abordagem B (2 Estágios / Por Derivação):** segmentação das 12 derivações (ou digitalização 1D dos traçados) seguida de classificador multi-derivação — mais robusta a mudanças de layout, velocidade do papel (25 vs. 50 mm/s) e ganho (10 vs. 5 mm/mV).

Todas as saídas passam por **calibração pós-treino** (*Temperature Scaling* ou regressão isotônica) e **limiares otimizados por classe clínica** (nunca `0.5` fixo). Exportação em **ONNX Runtime** para latência total `< 10s`.

### Estágio 5 — Explicabilidade por Derivação (`src/explainability/`)
- Uso de **Grad-CAM++ / Score-CAM** e atribuição por derivação (*Lead-level Attribution*) para evitar mapas borrados focados na grade.
- **Sanity check automatizado:** verifica se a relevância do mapa de calor está concentrada sobre os traçados das ondas e não em bordas ou rótulos de texto.
- Tradução estruturada para linguagem clínica mapeando derivações anatômicas (ex.: `II, III, aVF` → parede inferior; `V1–V4` → parede anterior).

---

## Contrato Preliminar da API (`api/`)

| Endpoint | Método | Descrição |
|---|---|---|
| `/health` | `GET` | Status do serviço, versão do modelo ONNX carregado e latência média |
| `/predict` | `POST` | Recebe imagem multipart, executa Estágios 1–5 e retorna JSON com probabilidades calibradas, VPP/VPN, derivações destacadas e heatmap em base64/URL assinada |

**Exemplo de rejeição pelo controle de qualidade (HTTP `422`):**
```json
{
  "status": "rejected",
  "quality_score": 0.31,
  "reasons": ["low_sharpness", "incomplete_grid"],
  "user_message": "Imagem tremida ou incompleta. Centralize todas as 12 derivações com boa iluminação e tente novamente."
}
```

---

## Auditoria e Monitoramento (`PostgreSQL`)

Cada análise aprovada grava um registro **sem PII bruta**:
- `analysis_id`, `created_at`, `model_version`, `latency_ms`
- `quality_score`, `pii_redacted: true`
- `predictions_json` (probabilidades calibradas e classes acima do limiar)
- `highlighted_leads` e referência à imagem anonimizada
- **Monitoramento em produção:** taxa de rejeição de qualidade, distribuição de classes previstas (alerta de *drift*), latência P95 e política de retreino versionado com validação obrigatória antes de promoção.
