"""Create explicit training text with provenance, without inventing visual captions."""
import re
import hashlib
import json

GENERIC_SCENE_NAMES = {'part', 'object', 'assembly', 'root', 'scene', 'model'}


def text_input_hash(row):
    fields = {key: row.get(key) for key in ('id', 'subject', 'prompt', 'attribution', 'family')}
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def words_from_label(label):
    return re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', label).replace('_', ' ').replace('-', ' ').strip()


def training_text(row, scene_label):
    quoted = re.search(r'"([^"\n]+)"', row.get('attribution') or '')
    if row.get('subject'):
        title, title_source = words_from_label(row['subject']), 'dataset.subject'
    elif quoted:
        title, title_source = words_from_label(quoted.group(1)), 'dataset.attribution'
    elif scene_label and scene_label.lower() not in GENERIC_SCENE_NAMES:
        title, title_source = words_from_label(scene_label), 'usd.default_prim'
    elif row.get('family') and not str(row['family']).isdigit():
        title, title_source = words_from_label(str(row['family'])), 'dataset.family'
    else:
        title, title_source = row['id'], 'asset_id'
    prompt = row.get('prompt')
    description = prompt if prompt else f'Voxel representation of {title}.'
    description_source = 'dataset.prompt' if prompt else 'generated_template'
    return dict(title=title, title_source=title_source, description=description,
                description_source=description_source, has_source_description=bool(prompt),
                text_quality=('source_description' if prompt else
                              'identifier_only' if title_source == 'asset_id' else 'title_only'))
