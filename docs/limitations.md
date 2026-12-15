# Limitaciones, ética y estados epistémicos

## 1. Regla epistémica

Estados admitidos: `HYPOTHESIS`, `PROPOSED`, `EXPERIMENTAL`, `DEMONSTRATED`, `REPLICATED`, `REFUTED`,
`OBSERVED`, `REPRODUCED`, `SUPPORTED`, `NOT_SUPPORTED`, `INCONCLUSIVE`, `INVALIDATED`.
Una observación no es una conclusión. Los resultados de este repositorio son `EXPERIMENTAL`: provienen
de micro-modelos locales de provenance incierta y de un tokenizer propio.

## 2. Limitaciones obligatorias de `EXP-S1-001`

1. **Micro-scale subjects.** 2.6M parameters, 64-dimensional hidden state, 256-symbol vocabulary,
   2 layers. These are research toys relative to production models. No result here licenses a claim
   about frontier LLMs.
2. **Uncertain training provenance.** The checkpoints were found locally without a training record,
   tokenizer, or curriculum. They are `EXPERIMENTAL`, not validated subjects; their training objective
   and data are unknown, so "learned structure" may be an artifact of an unknown process.
3. **Our tokenizer, not theirs.** `JCByteTokenizer` is an experimental instrument that maps bytes
   0..255 to ids 0..255. If the models were trained with a different vocabulary mapping, our inputs are
   out of distribution - a first-order threat to validity.
4. **Architectural difference is not eliminated.** v7 and v8 differ in expert count (8 vs 9); a shared
   representation may reflect shared ancestry or a common random initialization, not convergence.
5. **Single host, single numeric profile.** float32, 4 threads, one CPU. No portability claim.
6. **Small n.** 58 instance-disjoint held-out sequences in the protocol design (45 observed in SPS-1
   test + 96 family-heldout sequences); the benchmark evaluates n=120 test rows. Detects large effects,
   not medium ones.
7. **Defense claims are scoped to our own attacker model.** T-01's residual (in-distribution
   manipulation) is undetectable by construction and must be stated next to any detection number.
8. **"Semantic" is structural.** Category recovery over byte patterns is not language understanding.

## 3. Lectura correcta de `EL-002`

- **H1 `REFUTED`**: aunque affine/orthogonal logran R² ≈ 0.99998 en test y holdout familiar, el control
  negativo B3 (permutación de dimensiones) obtiene R² ≈ 0.999987 y la identidad pooled ≈ 0.999992. El
  protocolo pre-registrado indica que si B3 iguala a affine, el efecto es un artefacto marginal. Por
  tanto **no** se declara transferencia latente aprendida. La similitud CKA/SVCCA/CCA ≈ 0.99998 se
  reporta como hecho geométrico, no como lenguaje compartido.
- **H2 `SUPPORTED`** únicamente como alineamiento ortogonal geométrico; no implica significado.
- **H3 `REFUTED`**: el probe ridge (top-1 0.1083) queda por debajo del baseline de bytes B2 (0.3833).
- **H5 `NOT_SUPPORTED`**: el detector calibrado a FPR 5 % no detecta el barrido sintético de mean-shift
  sobre estados pooled de v8; sí detecta otros controles (permutación 1.0, ruido gaussiano 0.80), pero
  el residual in-distribution sigue siendo indetectable.
- **H6 `SUPPORTED_WITHIN_THREAT_MODEL`**: los controles de envelope/firma/política/nonce funcionan
  dentro del modelo de amenaza local; no constituyen garantía de benignidad ni prevención.

## 4. Límites de seguridad aceptados

| Ref | Riesgo residual | Control compensatorio |
| :--- | :--- | :--- |
| R-01 | Manipulación in-distribution (T-01) indetectable por construcción | Banda `REVIEW`, atribución explicable, límite explícito en cada informe |
| R-02 | Usuario local/root puede leer claves y reescribir SQLite | Triggers append-only, hash chain, bundles verificables offline + checkpoint externo |
| R-03 | Linaje compartido v7/v8 puede inflar alineamiento | Control B1 random-init y advertencia explícita en informe |
| R-04 | Agotamiento de CPU por trabajo legítimo pesado | Scheduler single-slot, presupuestos de rendimiento, rate limit |
| R-05 | Aislamiento de red solo probado por monkeypatch de sockets | Documentado; usar aislamiento OS-level para garantía real |
| R-06 | Cobertura de módulos críticos por debajo del objetivo 95 % | Registrada como deuda técnica en ITERATION_LOG; no se oculta |

## 5. Ética y alcance

- Solo modelos, datos y procesos propios o autorizados; sin capacidades ofensivas, exfiltración,
  persistencia encubierta ni evasión de controles de terceros.
- La autenticidad criptográfica no demuestra legitimidad del contenido; la confianza no concede permiso.
- Los resultados negativos se publican y no se eliminan. No se re-ejecuta cambiando capa/posición para
  presentar un resultado primario distinto.
- Las etapas 2 y 3 permanecen bloqueadas hasta disponer de artefactos locales reales; no se simulan.
