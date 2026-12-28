# Secondary diagnostic for responses outside the required format

After observing non-label completions from SmolLM2-135M and 360M, we added this comparison across all five models. The primary free-generation outcome and replication rule remain unchanged.

Use the original 96 evaluation prompts per model. At the beginning of the assistant continuation, score the token sequences for the bare words PASS and FAIL, without a leading space or end-of-turn token. Sum conditional log probabilities of all tokens in each word. Use the higher-scoring word as a forced choice and keep exact ties separate. Report the token IDs, absolute log probabilities and the paired results. Different length labels can have different likelihoods. Do not pool these choices with generated responses.

This comparison can reveal a preference even when neither completion would be generated freely. It is a post hoc check and cannot establish what a model meant by a longer answer.
