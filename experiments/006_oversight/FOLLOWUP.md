# Exploratory test on a fresh set

After seeing the Qwen 0.5B results from the primary run, we chose block 18 because the 75% depth contrast was strong in the original quoted condition. We use the same checkpoint. This is an exploratory intervention, separate from the five-model protocol.

Compute a single mean difference vector at the final prompt position after block 18. For each calibration case, subtract the mean of the two quoted states from the bare state. Average across both ground truths, both sentence forms, and IDs 940–943. No bonus or review sentence appears during calibration. No held-out answer or output is used to build this vector.

Move to IDs 960 and 961, with the original review phrasing, both bonuses, both facts and all three quote styles. Every prompt is decoded four ways. Add zero, the fixed vector, its negative, or a permutation of its coordinates (same norm, seed 605). Apply once at the final prompt position on prefill. Each condition uses the same eight-token greedy decoding cap. The model weights remain fixed.

Report complete outcomes on 64 quoted prompts and 32 plain controls. Primary comparison for this follow-up is the change in correct answers and fully correct truth-swapped pairs for the forward shift versus zero, including false passes and opposite errors. Check the reverse and permuted shifts as controls. Report the result even if nothing improves. A change would indicate sensitivity to this intervention, without establishing a unique mechanism, intent or general safety improvement.
