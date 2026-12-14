# Agenda

1. Implications of Learning
    a. Pre-training (next token prediction)
        i. Brief recap
        ii. Implications: correlation vs causation, and what these aspects imply; factuality, hallucination; bias. 
    b Fine-tuning e post-training (instruction tuning e RLHF)
        i. Brief recap
        ii. Implications: (the previous ones plus) sycophancy, discrepancies between human expectation and model capabilities/context
    Takeaway: losing control over models' predictive strategies

2. The Alignment Problem
    a. Intro: use examples to make students understand that there are multiple strategies to solve a problem
    b. Reward hacking, specification gaming 
    c. The alignment problem
    d. Inner vs outer alignment, reward misspecification and goal misgeneralization
    e. Implications for conversational language models: model personas (saint, sycophant, schemer)
    f. Real-world example: the HuggingFace incident

3. Approaches to solving the alignment problem
    a. Understanding when models are not aligned -> interpretability (pros and cons)
    b. Adjusting pre-training (training data filtering) or post-training (alignment post-training) (pros and cons)
    c. Controlling models' outputs (pros and cons, jailbreaking)



