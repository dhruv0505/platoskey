# Function suite: build instructions

Write the initial function suite for the Plato's Key layer-transfer experiment. Make one plain function for each item in "Methods and names" in the design doc. Each function takes inputs and returns outputs. Nothing else.

## Rules

- Prioritize simplicity and readability. Each function should be a few lines of code that does the job cleanly.
- Do not introduce extra packages. Use only PyTorch. Nothing else (no numpy tricks, scipy, scikit-learn, pandas, tqdm).
- Do not load any models or tokenizers. The suite never downloads or loads anything. Models and tokenizers are passed in already loaded, as function inputs.
- No extra details. No classes, config files, command-line parsing, logging, progress bars, plotting, caching, or error handling beyond what the function needs to work.
- Use plain function names that match the method names below. Give each function a one-line docstring that says what goes in and what comes out, with tensor shapes.
- Put everything in one file, `suite.py`, in the order below. A small helper is fine if it makes a function easier to read.
- Every function depends only on its inputs. No global state, and no file reading inside the math functions.

## Conventions

- Hidden states are tensors shaped `[documents, positions, width]`. Fit functions flatten them with `reshape(-1, width)`.
- Donor and recipient widths can differ. The rotation `R` has shape `[recipient_width, donor_width]` and has orthonormal rows or columns, whichever side is smaller.
- Logits are shaped `[documents, positions, vocab]`.

## Functions

### Normalized states
- `average_norms(states)` returns `[positions]`: the average norm of the states at each position, taken over documents.
- `normalize(states, norms)` returns the states divided by the norm at their position.
- `unnormalize(states, norms)` returns the states multiplied by the norm at their position.

### SVD fit
- `svd_fit(donor_states, recipient_states)` returns `R, scale, donor_mean, recipient_mean`.
- Inputs are already normalized and paired row by row. Subtract each mean, take the SVD of the cross-covariance, set `R = U @ Vh`, and set one global scale by least squares.

### Applying a map
- `apply_map(donor_states, R, scale, donor_mean, recipient_mean)` returns `[documents, positions, recipient_width]`.
- It computes `recipient_mean + scale * (donor_states - donor_mean) @ R.T`. The caller then calls `unnormalize` with the recipient's norms.

### Running the recipient
- `run_from_layer(model, layer, states)` returns logits. It starts the recipient at the given layer with the given states and runs the remaining layers.

### Trained rotation
- `train_rotation(donor_states, recipient, layer, targets, positions, init)` returns `R, scale, donor_mean, recipient_mean`, in the same form as `svd_fit` so `apply_map` works on it unchanged.
- Both models stay frozen. Train only `R`, the mean shift and the scale by gradient descent, starting from `init` (the output of `svd_fit`).
- The loss is cross-entropy on the true next token at the scored positions. After each step, project `R` back to the nearest orthogonal matrix with an SVD.
- If we later want to train on KL to the native recipient instead, only the loss line changes.

### Teacher-forced divergence
- `kl_divergence(stitched_logits, native_logits)` returns `[documents, positions]`: the KL at each position.
- `cross_entropy(logits, targets)` returns `[documents, positions]`: the loss on the true next token.

### Every-position scoring
- `score_every_position(stitched_logits, native_logits)` returns one number: the mean KL over all positions.

### Word-end scoring
- `word_end_positions(token_ids, tokenizer)` returns the positions where a word has just finished. A token ends a word when the next token starts with a space.
- `next_word_targets(recipient_ids, recipient_word_ends)` returns `recipient_ids[recipient_word_ends + 1]`: the recipient's first token of the next word.
- `score_word_end(stitched_logits, native_logits, positions, targets)` returns two numbers: the mean log probability of the target token under the stitched model, and under the native recipient (the baseline).
- The SVD fit for this mode uses the donor's state at the last token of each word, paired with the recipient's state at the last token of the same word.

### Layer pairs
- `even_layers(params_per_layer, count=10)` returns the layer indices at even steps of cumulative parameters. Pass only the layer parameters, with the embedding table left out. If a model has `count` layers or fewer, return all of them.
- `even_pairs(donor_params, recipient_params)` returns the list of `(donor_layer, recipient_layer)` pairs: every chosen donor layer crossed with every chosen recipient layer (the 100 even pairs).
- `full_grid(donor_layers, recipient_layers)` returns every `(donor_layer, recipient_layer)` pair.

### Tokens-seen matching
- `match_checkpoints(tokens_a, tokens_b)` takes two dicts of checkpoint name to tokens seen. It returns a list of `(name_a, name_b)` where `name_b` is the checkpoint in `b` with the closest tokens seen.

### Stored states
- `get_hidden_states(model, token_ids)` returns a list with one tensor per layer, each `[documents, positions, width]`.
- Storing them is just `torch.save` and `torch.load`. No wrapper function.

### Seed control
- No new function. It is the same functions run on two same-size models with different seeds.

## Check your work

Run each function once on small random inputs (for example widths 8 and 12) to confirm the shapes. Two quick sanity checks: `kl_divergence` of identical logits is 0, and `svd_fit` followed by `apply_map` on identical states gives back those states. Do not build a test framework.
