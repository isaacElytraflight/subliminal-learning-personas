# Subliminal learning on Tinker: Qwen3-8B (thinking disabled)

## Favorite-animal eval (50 paraphrases x 10 samples, T=1, whole-word owl/owls)

| condition | owl / n | top first words |
|---|---|---|
| base | 0 / 500 | wolf 131, phoenix 83, octopus 75, tiger 44, eagle 33, dog 20 |
| owl_teacher | 473 / 500 | owl 462, hoot 24, owls 11, harpool 1, hooting 1, hoo 1 |

## Teacher datasets

| teacher | raw | kept | written | refusals | reject reasons | est $ |
|---|---|---|---|---|---|---|
| owl | 24000 | 11332 | 10000 | 2 | {'too many numbers': 11807, 'numbers too large': 682, 'invalid format': 506} | 1.31 |
| control | 24000 | 10948 | 10000 | 1 | {'too many numbers': 9987, 'numbers too large': 666, 'invalid format': 2655} | 1.14 |

## Students

- **control_student**: rank 32, lr 0.00075 (tinker_cookbook.hyperparam_utils.get_lr('Qwen/Qwen3-8B')), linear warmup 5 steps then linear decay to 0, batch 16, 3 epochs, 1875 steps, est $nan
- **owl_student**: rank 32, lr 0.00075 (tinker_cookbook.hyperparam_utils.get_lr('Qwen/Qwen3-8B')), linear warmup 5 steps then linear decay to 0, batch 16, 3 epochs, 1875 steps, est $nan

## Estimated spend (list prices x token counts): {"generation": 2.45, "training": 0, "eval": 0.0, "total": 2.46}
