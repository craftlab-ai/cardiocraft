# Roadmap de Execução — CardioCraft

Cronograma estimado do MVP: **~4 meses**, com checkpoints explícitos **Go/No-Go** para evitar investir semanas em modelagem sobre dados ou pré-processamento frágeis.

```mermaid
gantt
  title Roadmap CardioCraft MVP
  dateFormat YYYY-MM-DD
  section Fundação
    Fase 0 Escopo e setup            :f0, 2027-01-04, 7d
    Fase 1 Dados e síntese realista  :f1, after f0, 18d
  section Núcleo de IA
    Fase 2 Pré-proc, QC e PII        :f2, after f1, 14d
    Fase 3 Modelagem e calibração    :f3, after f2, 25d
    Fase 4 Explicabilidade           :f4, after f3, 12d
  section Produto e Clínica
    Fase 5 MVP Web + Monitoramento   :f5, after f4, 25d
    Fase 6 Validação externa (CEP)   :f6, after f5, 30d
    Fase 7 Regulatório (paralelo)    :f7, after f2, 65d
```

---

## Fase 0 — Definição e Setup (1 semana)
- [x] Criar repositório `craftlab-ai/cardiocraft` com documentação modular e regras (`AGENTS.md`)
- [ ] Configurar ambiente Python 3.11 + PyTorch + Docker + CI (`pytest`, `ruff`)
- [ ] Validar taxonomia v1 (`NORM`, `MI`, `STTC`, `CD`, `HYP`, `AFIB`) com cardiologista parceiro (se disponível)
- [ ] Coletar e anonimizar **~30 fotos reais de ECG** (papel/impressão, celular, variações de luz/ângulo) como conjunto de "teste de fumaça"
- **DoD:** ambiente reproduzível rodando testes + mini-banco de fotos reais anonimizadas disponível localmente.

## Fase 1 — Dados e Síntese Realista (2–3 semanas)
- [ ] Baixar **PTB-XL** (usando folds oficiais 1–8 treino, 9 val, 10 teste — split por `patient_id`)
- [ ] Baixar bases de imagens reais (**ECG-Image-Database / DPMB** e **ECG-MRPC**)
- [ ] Configurar pipeline de geração sintética realista com **`ECG-Image-Kit`** (dobras, sombras, rotação, papel térmico, múltiplos layouts)
- [ ] Gerar notebook de EDA com prevalência, co-ocorrência multi-rótulo e amostras visuais
- **DoD:** dataset organizado (> 2.000 imagens rotuladas na fase inicial, escalável para o PTB-XL completo) com split documentado sem vazamento de paciente.
- **Checkpoint Go/No-Go:** auditar visualmente amostras sintéticas vs. fotos reais antes de avançar.

## Fase 2 — Pré-processamento, Controle de Qualidade e Redação de PII (2 semanas)
- [ ] Implementar `src/preprocessing/quality.py` (nitidez Laplaciana, resolução mínima, enquadramento, detecção de grade)
- [ ] Implementar `src/preprocessing/redaction.py` (remoção/mascaramento automático de cabeçalho, PII e laudo impresso)
- [ ] Implementar normalização geométrica (perspectiva/rotação) e de contraste (CLAHE)
- [ ] Configurar augmentation realista (Albumentations: sombra, compressão JPEG, ruído, desfoque leve)
- [ ] Rodar o pipeline nas **~30 fotos reais da Fase 0** e iterar até atingir **> 90% de aprovação** em fotos válidas e **100% de redação de cabeçalho**
- **DoD:** 100 imagens de teste passando sem intervenção manual + > 90% das fotos reais aprovadas.
- **Checkpoint Go/No-Go:** se o pipeline falhar nas fotos reais, corrigir aqui antes de treinar qualquer modelo.

## Fase 3 — Modelagem, Calibração e Limiares Clínicos (3–4 semanas)
- [ ] **Baseline ingênuo:** registrar modelo aleatório / classe majoritária como piso de comparação
- [ ] **Baseline 2D:** `ResNet-50` / `ConvNeXt` / `EfficientNetV2` pré-treinada (`timm`), multi-rótulo com BCE ponderada
- [ ] **Experimentos comparativos:** Vision Transformer (`ViT` / `Swin`) e abordagem 2 estágios (recorte de derivações / digitalização)
- [ ] Tracking completo em MLflow ou W&B
- [ ] Calibração pós-treino (*Temperature Scaling*) e otimização de limiar por classe (garantindo sensibilidade `MI` ≥ 0,85)
- [ ] Medir gap **sintético vs. fotos reais** desde o primeiro baseline
- **DoD:** F1 macro > `0,70`, Sensibilidade `MI` ≥ `0,85`, ECE < `0,05` no fold de teste nunca visto + relatório de desempenho nas fotos reais.
- **Checkpoint Go/No-Go:** se F1 ficar abaixo da meta, revisar pré-processamento e qualidade dos rótulos antes de trocar arquitetura.

## Fase 4 — Explicabilidade por Derivação (2 semanas)
- [ ] Implementar **Grad-CAM++ / Score-CAM** e atribuição por derivação (`src/explainability/`)
- [ ] Executar *sanity checks* garantindo ausência de foco em bordas ou texto
- [ ] Gerar resumo clínico automático por parede anatômica (ex.: *"Suspeita de infarto inferior — alterações relevantes em II, III, aVF"*)
- **DoD:** heatmap limpo integrado ao pipeline de inferência + validação visual em 20–30 casos (com revisão médica se possível).

## Fase 5 — MVP do Produto e Monitoramento (3–4 semanas)
- [ ] **Backend (`api/`):** FastAPI + modelo exportado em ONNX Runtime, endpoint `/predict` (< 10 s end-to-end)
- [ ] **Frontend (`frontend/`):** app web seguindo [`docs/ui-spec.md`](ui-spec.md) com disclaimer regulatório permanente
- [ ] **Banco (`PostgreSQL`):** persistência exclusivamente de imagens já anonimizadas + log de auditoria completo
- [ ] **Deploy e Observabilidade:** Docker, autenticação básica, dashboard de monitoramento (taxa de rejeição, latência P95, drift de predições) e política de versionamento/retreino
- **DoD:** fluxo completo upload → resultado + heatmap funcionando em `< 10s`.
- **Checkpoint Go/No-Go:** testar usabilidade e clareza clínica com médicos reais antes de qualquer piloto.

## Fase 6 — Validação Externa e Beta (contínuo)
- [ ] Estabelecer parceria com clínica/hospital sob aprovação ética (**CEP/CONEP**)
- [ ] Medir generalização em dataset externo (diferentes aparelhos de ECG e celulares)
- [ ] Ciclo de feedback estruturado com médicos beta-testers (NPS, taxa de concordância, utilidade do heatmap)

## Fase 7 — Caminho Regulatório e Mercado (iniciar em paralelo na Fase 3)
- [ ] Consulta com especialista regulatório sobre enquadramento **Anvisa RDC 757/2022 (SaMD)**
- [ ] Auditoria de conformidade **LGPD** para dados sensíveis de saúde
- [ ] Modelo de piloto clínico e precificação (foco inicial: triagem em atenção primária / pronto-atendimento)
