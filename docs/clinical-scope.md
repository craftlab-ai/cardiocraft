# Escopo Clínico, Dados, Métricas e Regulatório — CardioCraft

## 1. Taxonomia Diagnóstica (MVP v1)

O modelo é **multi-rótulo** (um mesmo paciente pode apresentar múltiplas alterações simultaneamente). A v1 cobre as **5 superclasses diagnósticas do PTB-XL** acrescidas de **Fibrilação Atrial (`AFIB`)** devido ao alto impacto clínico em triagem:

| Código | Classe Clínica | Observação |
|---|---|---|
| `NORM` | ECG Normal | Ausência de achados patológicos principais |
| `MI` | Infarto do Miocárdio | Prioridade máxima de sensibilidade (falso negativo crítico) |
| `STTC` | Alteração de ST/T | Isquemia, sobrecarga ou alterações inespecíficas de repolarização |
| `CD` | Distúrbio de Condução | Bloqueios de ramo, bloqueios AV, fasciculares |
| `HYP` | Hipertrofia | Sobrecarga ventricular/atrial |
| `AFIB` | Fibrilação Atrial | Arritmia sustentada mais comum; triagem de risco cardioembólico |

> Expansões futuras (v1.1+): subdivisão de infarto por parede (anterior, inferior, lateral), elevação aguda de ST (STEMI) e outras arritmias de ritmo (`AFL`, `STACH`, `SBRAD`).

---

## 2. Estratégia de Dados e Prevenção de Vazamento

### Fontes Públicas
1. **PTB-XL:** base principal de sinais 12 derivações (21.799 registros, 18.869 pacientes) com rótulos SCP-ECG hierárquicos.
2. **Geração Sintética Realista (`ECG-Image-Kit` — PhysioNet / Emory):** renderização dos sinais do PTB-XL em imagens realistas simulando dobras, rugas, manchas, sombras, rotação, papel térmico, ruído de câmera e múltiplos layouts (3×4+1, 6×2, 12×1).
3. **ECG-Image-Database / DPMB e ECG-MRPC:** imagens reais/impressas para validação de domínio real.
4. **Banco Interno de "Teste de Fumaça" (Fase 0):** ~30 fotos reais de ECGs (papel/impressão) tiradas por celular em condições variadas de luz e ângulo, **100% anonimizadas**, usadas desde a Fase 2 para medir o gap sintético → real.

### Regras Inegociáveis de Divisão
- **Split estritamente por `patient_id`** (usando os folds estratificados oficiais do PTB-XL: folds 1–8 treino, fold 9 validação, fold 10 teste). Nunca dividir por registro ou por imagem sintética gerada.
- Documentar prevalência e razão de desbalanceamento por classe no notebook de EDA antes de iniciar o treino.

---

## 3. Métricas de Sucesso (Técnicas e Clínicas)

| Categoria | Métrica | Meta MVP | Justificativa |
|---|---|---|---|
| Desempenho global | **F1 Macro** (teste nunca visto) | **> 0,70** | Evita viés otimista de classes majoritárias |
| Segurança clínica | **Sensibilidade `MI`** | **≥ 0,85** | Minimiza falsos negativos em infarto |
| Discriminação | **AUROC por classe** | **> 0,85** | Avalia ranqueamento independente do limiar |
| Calibração | **ECE** (*Expected Calibration Error*) | **< 0,05** | Garante que "80% de probabilidade" signifique ~80% real |
| Calibração | **Brier Score** | Monitorado | Penaliza erros confiantes |
| Comunicação médica | **VPP e VPN por classe** | Reportado na UI | Linguagem padrão de decisão clínica |
| Engenharia | **Latência end-to-end** | **< 10 s** | Usabilidade real em pronto-atendimento/triagem |
| Qualidade de entrada | **Aprovação em fotos reais válidas** | **> 90%** | Garante que o quality gate não bloqueie fotos utilizáveis |

---

## 4. Caminho Regulatório, Ética e Privacidade (Brasil)

- **Posicionamento do Produto:** ferramenta de **triagem e apoio à decisão clínica** (nunca diagnóstico autônomo). Disclaimer obrigatório em todas as telas e relatórios exportados.
- **Anvisa (RDC 757/2022 — SaMD):** softwares de apoio à decisão médica podem requerer enquadramento e registro como Software como Dispositivo Médico. Parecer regulatório especializado deve iniciar **em paralelo a partir da Fase 3** (não apenas no final).
- **LGPD (Lei 13.709/2018):** dados de saúde são dados pessoais sensíveis. Mitigação desde o design (*Privacy by Design*): redação automática de PII no cabeçalho antes da persistência, criptografia em trânsito e repouso, consentimento explícito e trilha de auditoria.
- **Validação Externa (Fase 6):** qualquer coleta prospectiva ou retrospectiva com hospitais/clínicas parceiras exige aprovação em **Comitê de Ética em Pesquisa (CEP/CONEP)**.
