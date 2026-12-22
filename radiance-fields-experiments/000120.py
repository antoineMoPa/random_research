"""Train a scratch voxel autoencoder with four-object scenes at 25% of the dataset."""
import argparse
from importlib import import_module
import math

import torch

previous = import_module('000119')
data = previous.data
training = previous.training

NUMBER = 120
BASELINE = 119
QUAD_SEED = 120
QUAD_SCALE = .57
RADIUS = 10
SIZE = previous.SIDE


@torch.no_grad()
def four_object_scene(objects, azimuth):
    """Place four distinct objects around a shared occupied voxel."""
    center = SIZE // 2
    device = objects[0][0].device
    total_mass = torch.zeros(previous.VOXELS, device=device)
    color_mass = torch.zeros((previous.VOXELS, 3), device=device)
    transmittance = torch.ones_like(total_mass)
    for i, (indices, rgba) in enumerate(objects):
        angle = azimuth + i * math.pi / 2
        requested_shift = torch.tensor([math.cos(angle), 0, math.sin(angle)], device=device) * RADIUS
        xyz = previous.scaled_coordinates(indices, QUAD_SCALE)
        low, high = xyz.amin(0), xyz.amax(0)
        valid = ((xyz >= high + center - (SIZE - 1)) & (xyz <= low + center)).all(dim=1)
        if not valid.any():
            xyz = previous.scaled_coordinates(indices, previous.FALLBACK_SCALE)
            valid = torch.ones(len(xyz), device=device, dtype=torch.bool)
        distance = (xyz - (center - requested_shift)).square().sum(-1)
        anchor = xyz[distance.masked_fill(~valid, torch.inf).argmin()]
        rgb, alpha = previous.splat(xyz + center - anchor, rgba)
        common_index = center * (SIZE * SIZE + SIZE + 1)
        assert alpha[common_index] > 0, 'Each object must occupy the common center voxel'
        color_mass.add_(rgb * alpha[:, None])
        total_mass.add_(alpha)
        transmittance.mul_(1 - alpha)
    color = color_mass / total_mass.clamp_min(1e-6)[:, None]
    return torch.cat((color, 1 - transmittance[:, None]), dim=-1).view(SIZE, SIZE, SIZE, 4)


def groups_of_four(pairs, count):
    subjects = [left for left, _, _ in pairs]
    generator = torch.Generator().manual_seed(QUAD_SEED)
    groups = []
    while len(groups) < count:
        permutation = torch.randperm(len(subjects), generator=generator).tolist()
        for start in range(0, len(subjects), 4):
            groups.append(tuple(subjects[i] for i in permutation[start:start + 4]))
            if len(groups) == count:
                break
    assert len({frozenset(group) for group in groups}) == count
    azimuths = (torch.rand(count, generator=generator) * (2 * math.pi)).tolist()
    return list(zip(groups, azimuths, strict=True))


def fit(model, corpus, pairs, quads, steps, rates, *, encode=None, host_cache=False, extra_loss=None,
        image_code_mix=0.0):
    fields, images = previous.cache_inputs(corpus, pairs)
    for i, (group, azimuth) in enumerate(quads, 1):
        field = four_object_scene([fields[subject] for subject in group], azimuth)
        # Keep the extra cache on the host. A batch reads at most two four-object fields.
        fields.append(tuple(part.cpu() for part in previous.sparse(field)))
        if i % 512 == 0 or i == len(quads):
            print(f'Cached {i:,}/{len(quads):,} four-object scenes', flush=True)
    if host_cache:
        fields = [tuple(part.cpu() for part in row) for row in fields]
        torch.cuda.empty_cache()
        print('Moved sparse training fields to host memory', flush=True)

    # Three batches of 2/2/2 and one of 3/3/0. Rotate the original-only slot
    # so the periodic render loss sees the same mixture as the voxel loss.
    counts = [3 if i % 4 == (i // 4) % 4 else 2 for i in range(steps)]
    original_draws = sum(counts)
    quad_draws = steps * previous.BATCH_SIZE - 2 * original_draws
    generator = torch.Generator().manual_seed(QUAD_SEED)
    singles = iter(previous.shuffled_indices(len(corpus), original_draws, generator).tolist())
    paired = iter((previous.shuffled_indices(len(pairs), original_draws, generator) + len(corpus)).tolist())
    combined = iter((previous.shuffled_indices(len(quads), quad_draws, generator) + len(corpus) + len(pairs)).tolist())

    def batches():
        for count in counts:
            originals = [next(singles) for _ in range(count)]
            scenes = [next(paired) for _ in range(count)]
            scenes.extend(next(combined) for _ in range(previous.BATCH_SIZE - 2 * count))
            yield originals, scenes

    print(f'Training {steps:,} batches with {quad_draws:,} four-object samples', flush=True)
    return previous.train_batches(model, fields, images, batches(), steps, rates,
                                  encode=encode, extra_loss=extra_loss, image_code_mix=image_code_mix)


def unseen_quads(names, fields):
    for i in range(len(fields)):
        indices = [(i + offset) % len(fields) for offset in range(4)]
        name = ' + '.join(names[j] for j in indices)
        target = four_object_scene([previous.sparse(fields[j]) for j in indices], i * 2.39996)
        yield 'Four objects', name, target


def main(*, number=NUMBER, baseline_number=BASELINE, latent_dim=1024):
    out = data.DATA / str(number)
    checkpoint = out / 'runs/latent/training.pt'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    corpus, _, dataset, _ = data.expanded_corpus()
    pairs = previous.pairing(corpus.specs)
    originals = len(corpus) + len(pairs)
    quads = groups_of_four(pairs, round(originals / 3))
    total = originals + len(quads)
    steps = round(previous.STEPS * total / originals)
    manifest = [dict(objects=[corpus.specs[i]['name'] for i in group], azimuth=azimuth)
                for group, azimuth in quads]
    source_dir = data.DATA / str(baseline_number)
    baseline_info = training.read(source_dir / 'provenance.json')
    assert training.digest(dataset) == baseline_info['dataset_sha256']
    if (source_dir / 'four-object-scenes.json').is_file():
        assert manifest == training.read(source_dir / 'four-object-scenes.json')
        assert steps == baseline_info['field_steps']
    previous.write_json(out / 'four-object-scenes.json', manifest)
    architecture = training.read(data.DATA / '117/provenance.json')['config']
    config = training.Config.from_dict(dict(training.read(training.PARENT / 'provenance.json')['config'],
                                           width=architecture['width']))

    def voxel_model(dim):
        model = training.LatentFields(config, architecture['latent_widths'], architecture['rgba_width'],
                                      latent_dim=dim)
        del model.stages, model.image_encoder
        return model.cuda()

    torch.manual_seed(previous.MODEL_SEED)
    torch.set_float32_matmul_precision('high')
    model = voxel_model(latent_dim)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    print(f'Experiment {number} · {latent_dim:,} latent values · {parameters:,} parameters', flush=True)
    rates = baseline_info.get('learning_rates')
    if rates is None:
        rates = dict(field=baseline_info['learning_rate'], field_min=baseline_info['minimum_learning_rate'])
    if args.report_only:
        saved = torch.load(checkpoint, weights_only=True, mmap=True, map_location='cpu')
        model.load_state_dict(saved['state'])
        elapsed = saved['training_seconds']
    else:
        history, elapsed = fit(model, corpus, pairs, quads, steps, rates)
        pending = checkpoint.with_suffix('.pending')
        torch.save(dict(state=model.state_dict(), history=history, training_seconds=elapsed), pending)
        pending.replace(checkpoint)
    print('Training checkpoint ready. Evaluating unseen singles, pairs and fours.', flush=True)
    source = source_dir / baseline_info['checkpoint']
    assert training.digest(source) == baseline_info['checkpoint_sha256']
    baseline = voxel_model(baseline_info.get('latent_dim', 1024))
    baseline.load_state_dict(torch.load(source, mmap=True, weights_only=True, map_location='cpu')['state'])
    scores, pictures = previous.evaluate(model.eval(), baseline.eval(), corpus, number=number,
                                         baseline_number=baseline_number, output_dir=out, additional_scenes=unseen_quads)
    previous.write_json(out / 'voxel-scores.json', scores)
    previous.write_json(out / 'provenance.json', dict(
        experiment=number, initialization='random', comparison=baseline_number, checkpoint=str(checkpoint.relative_to(out)),
        latent_dim=latent_dim, parameters=parameters,
        checkpoint_sha256=training.digest(checkpoint), dataset_sha256=baseline_info['dataset_sha256'],
        distinct_meshes=previous.PAIR_COUNT, pair_scenes=len(pairs), four_object_scenes=len(quads),
        total_entries=total, four_object_fraction=len(quads) / total, field_steps=steps,
        model_seed=previous.MODEL_SEED, pair_seed=previous.PAIR_SEED, quad_seed=QUAD_SEED,
        quad_scale=QUAD_SCALE, learning_rates=rates, training_seconds=elapsed, viewer='experimental'))
    description = (
        f'Trained from random initialization with a {latent_dim:,}-value latent. Added {len(quads):,} four-object scenes to '
        f'{originals:,} original entries for {total:,} total entries. Each group contains four '
        f'distinct source meshes brought together at one occupied voxel. Four-object scenes are '
        f'{len(quads) / total:.1%} of the corpus. Training used {steps:,} steps and took '
        f'{elapsed / 60:.1f} minutes after caching.'
    )
    previous.report(scores, pictures, elapsed, number=number, baseline_number=baseline_number, output_dir=out,
                    title='Four-object voxel compositions', description=description,
                    manifest_link='<a href="four-object-scenes.json">Four-object training scenes</a> · '
                                  '<a href="../119/pairs.json">Retained training pairs</a>')
    print('Report written', out / 'index.html', flush=True)


if __name__ == '__main__':
    main()
