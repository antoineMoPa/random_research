"""Train full-size 131 from scratch at sweep-132 trial 10's learning rate."""
from importlib import import_module

combined = import_module('000131')
pipeline = combined.grid.pipeline
build_model = combined.build_model
FIELD_LR = 0.002554099295841728


if __name__ == '__main__':
    pipeline.main(
        number=133, dim=combined.grid.DIM, model_factory=build_model,
        encoder_kind='grid16_grouped_split_color', host_cache=True,
        extra_field_loss=combined.voxel_loss, extra_image_loss=combined.image_loss,
        learning_rate_scale=FIELD_LR / .0011,
        color_supervision=combined.grid.GRID + combined.color.COLOR + combined.grid.LOSS +
        ' Uses 131’s multiscale RGB difference losses at offsets 2, 4 and 8. '
        ' Starting learning rates follow sweep 132 trial 10; all other training settings match 131.',
    )
