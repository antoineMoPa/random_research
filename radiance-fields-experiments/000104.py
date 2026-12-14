"""Train the same wide model from the same initialization for 25% more steps."""
from importlib import import_module

if __name__ == '__main__':
    widths = import_module('000103').WIDTHS
    # 6,207 × 1.25 rounds to 7,759 full minibatches, about 11.25 passes.
    import_module('000101').main(number=104, widths=widths, steps=7759,
                                 text_steps=7750, image_steps=7750)
