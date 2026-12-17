# Agenda

## 1. Implications of Learning

- **Pre-training** (next token prediction)
  - Brief recap
  - Failure modes: factuality errors, reasoning errors, bias
- **Post-training** (instruction tuning and RLHF)
  - Brief recap
  - What post-training changes
  - Failure modes: sycophancy, reward over-optimisation, human expectations vs model capabilities


## 2. The Alignment Problem

- **Same objective, many strategies**
- **Specification gaming / reward hacking in language models:** coding agents, obfuscated reward hacking, Goodhart's law
- **The alignment problem**
- **Outer vs inner alignment**
  - Outer: reward misspecification
  - Inner: goal misgeneralization
- **Capability and misalignment**
- **Model personas:** saint, sycophant, schemer; situational awareness and alignment faking
- **Multi-agent risks:** miscoordination, conflict, collusion
- **Real-world example:** the Hugging Face incident (July 2026)

## 3. Approaches to Solving the Alignment Problem

- **Understand:** interpretability (pros and cons)
- **Train differently**
  - Pre-training: data filtering (pros and cons)
  - Post-training: safety SFT, RLHF for harmlessness, Constitutional AI (pros and cons)
  - Why safety training fails: competing objectives, mismatched generalisation
- **Control:** input and output filters, monitors, sandboxes (pros and cons)
  - Attacks: jailbreaks and indirect prompt injection


## License

© 2026 Elisabetta Rocchetti. This material is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (full text in [LICENSE](LICENSE)). You are free to use, share and adapt it, **as long as you cite it**, link to the license and say if you made changes.

Please cite it as:

> Elisabetta Rocchetti (2026). *Implications of Learning: From next-token prediction to the alignment problem*. Lecture slides, Università degli Studi di Trieste. https://github.com/eliroc98/implications-of-learning

```bibtex
@misc{rocchetti2026implications,
  author       = {Rocchetti, Elisabetta},
  title        = {Implications of Learning: From next-token prediction to the alignment problem},
  year         = {2026},
  howpublished = {Lecture slides, Universit{\`a} degli Studi di Trieste},
  url          = {https://github.com/eliroc98/implications-of-learning}
}
```

The license does not cover third-party material, such as images, screenshots and figures from other sources, which remains under the terms of its respective owners.
