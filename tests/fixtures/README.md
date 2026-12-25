# Numerical reference

`legacy_model.npz` was captured before migrating any algorithm code, from
`the_annotated_transformer.py` at commit
`debc9fd747bb2123160a98046ad1c2d4da44a567`.
The UTF-8 source SHA-256 is
`9562df56fc29a172dd9284e0d2ba68443b25e8733981fedf854d1f36cbc2e74b`.

Only top-level function/class definitions were compiled from the original AST.
This bypassed the unavailable TorchText imports and notebook example calls;
function bodies were not edited. Torch, nn, log_softmax, pad, LambdaLR, math,
copy and time were provided as their original imports. Capture environment:
Python 3.14.9, Torch 2.14.1+cu132, CPU, one Torch thread.

Configuration: seed 7; vocabulary sizes 11/11; N=1, d_model=8, d_ff=16,
h=2, dropout=0. The original attention module still has its own default 0.1
dropout, as constructed by `make_model`. Forward and gradient capture used
`eval()`; training capture used `train()` with seed 123. Source/target tensors
and the full initial state are included in the archive.

The first capture stores decoder output, generator log probabilities, summed
label-smoothed loss (smoothing 0.1, pad 2), and all parameter gradients from
`SimpleLossCompute`'s token-normalized backward pass. Output shape is (2,4,8),
summed loss is 8.772138595581055.

After clearing gradients, the same model trained on four identical batches,
using original `run_epoch`, `accum_iter=2`, fresh `TrainState`, Adam(lr=1,
betas=(0.9,0.98), eps=1e-9), and LambdaLR with `rate(step,8,1,4)`.
The archive includes epoch loss (1.2571316957473755), training counters,
all updated parameters, and residual gradients from the final batch.
This intentionally preserves the original accumulation/update timing.

Do not regenerate this fixture from migrated code to make a failing test pass.
