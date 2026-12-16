# Especificação de Interface (UI) — CardioCraft

A interface web do CardioCraft (baseada no mockup de referência *CardioLens AI*) foi projetada para leitura rápida por médicos em ambiente clínico, priorizando confiança calibrada, rastreabilidade visual e segurança regulatória.

---

## Fluxo de Telas

```mermaid
flowchart LR
  t1["Login"] --> t2["Upload / Câmera"]
  t2 --> t3{"Qualidade OK?"}
  t3 -->|"não"| t4["Tela de Rejeição:<br/>feedback acionável"]
  t4 --> t2
  t3 -->|"sim"| t5["Tela de Análise<br/>(ECG anonimizado + heatmap + resultado)"]
  t5 --> t6["Histórico de Análises"]
  t5 --> t7["Exportar Relatório (PDF)"]
```

---

## Tela Principal de Análise (Duas Colunas)

### Coluna Esquerda — Evidência Visual
- Imagem do ECG de 12 derivações (já com cabeçalho/PII redigido) sobre a grade clássica.
- **Mapa de calor Grad-CAM++** sobreposto com controle de opacidade (ligar/desligar camada para o médico inspecionar o traçado puro sem obstrução).
- **Selo de Controle de Qualidade:** ex. *"Aprovada — nitidez 0,87 · 12 derivações detectadas · PII removida"*.
- **Legenda das derivações destacadas:** ex. `II, III, aVF → parede inferior`.
- Barra inferior fixa para novo upload ou captura via câmera.

### Coluna Direita — Resultado Clínico Calibrado
- **Card de Alerta Principal:** suspeita mais provável com **probabilidade calibrada + VPP/VPN** da classe.
- **Barras de Probabilidade Multi-Rótulo:** exibição das demais classes (`MI`, `STTC`, `CD`, `HYP`, `AFIB`, `NORM`) ordenadas por risco.
- **Painel de Explicação Clínica:** resumo objetivo relacionando as derivações destacadas à hipótese sugerida.
- **Disclaimer Regulatório Permanente:** banner sempre visível (*"Ferramenta de apoio à decisão e triagem. Não substitui diagnóstico médico."*).
- **Metadados de Auditoria:** versão do modelo ONNX, ID da análise e tempo de processamento (`< 10s`).

---

## Identidade Visual

- **Tema do produto:** modo escuro em azul-slate (reduz fadiga visual em plantões).
- **Painel do ECG:** fundo claro com grade clássica para preservar a familiaridade clínica do papel milimetrado.
- **Código de cores de severidade:**
  - Vermelho: suspeita alta / atenção imediata (ex.: `MI` acima do limiar).
  - Laranja / Amarelo: atenção moderada (`STTC`, `CD`, `HYP`, `AFIB`).
  - Verde: baixa probabilidade / padrão `NORM`.

---

## Backlog de Telas a Projetar (Fase 5)

- [ ] Versão mobile (captura assistida com guia de enquadramento na câmera)
- [ ] Tela dedicada de rejeição de imagem ruim (com exemplos visuais de "foto boa vs. foto ruim")
- [ ] Tela de revisão/feedback do médico (concordar/discordar do achado para coleta de dados de melhoria)
- [ ] Dashboard de monitoramento em produção (taxa de rejeição, latência P95, drift de classes)
