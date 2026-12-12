"""Short, unambiguous text aliases for the same training targets."""

ALIASES = {
    'Car': 'flying van', 'Road van': 'van', 'Bench': 'park bench',
    'Streetlamp': 'street light', 'Bench vise': 'bench clamp',
    'Espresso machine': 'coffee machine', 'Kick scooter': 'push scooter',
    'Cash register': 'shop till', 'Microscope': 'lab microscope',
    'Metronome': 'tempo clock', 'Pedal trash bin': 'foot pedal bin',
    'Food processor': 'countertop food processor', 'Drawer cabinet': 'chest of drawers',
    'Wheelchair': 'mobility chair', 'Vacuum cleaner': 'floor vacuum',
    'Binoculars': 'field glasses', 'Internet router': 'Wi-Fi router',
    'Laptop': 'notebook computer', 'Traffic signal': 'traffic light',
    'City bus': 'transit bus', 'Control tower': 'airport tower',
    'Stove top': 'cooktop', 'Sailboat': 'sailing boat',
    'Champlain Bridge': 'cable-stayed bridge', 'Broad-canopy tree': 'broadleaf tree',
    'Fuel station': 'gas station', 'Chairlift pylon': 'lift tower',
    'Ski chalet': 'ski lodge', 'Snow groomer': 'piste groomer',
    'Bike-share bicycle': 'rental bike', 'Garden house': 'brick house',
    'Patrol officer': 'police officer', 'Pedestrian': 'standing pedestrian',
    'Traffic cone': 'road cone', 'Hex dumbbell': 'hexagonal hand weight',
    'Paint bucket': 'paint pail',
}
EVAL_ALIASES = {
    'Car': 'levitating delivery van', 'Road van': 'four-wheeled delivery van',
    'Ski chalet': 'mountain lodge', 'Chairlift pylon': 'ski lift support tower',
    'Snow groomer': 'snowcat', 'Bike-share bicycle': 'public rental bicycle',
    'Garden house': 'two-story brick home', 'Traffic cone': 'orange safety cone',
    'Hex dumbbell': 'hexagonal dumbbell', 'Paint bucket': 'blue pail',
}


def with_article(noun):
    if noun in ('binoculars', 'field glasses'):
        return f'a pair of {noun}'
    article = 'an' if noun[0].lower() in 'aeiou' else 'a'
    return f'{article} {noun}'


def short_prompt_groups(specs, previous_groups, *, inherited=None):
    def key(phrase):
        return phrase.casefold().strip(' .?!')

    training = [list(group) for group in inherited['training'][-4:]] if inherited else [[], [], [], []]
    held_out = ({name: list(group) for name, group in inherited['short_held_out'].items()} if inherited
                else {'short_label': [], 'short_alias': []})
    retained = len(training[0])
    targets = {}
    for i, spec in enumerate(specs[:retained]):
        for group in training:
            targets[key(group[i])] = spec['name']
    existing = {key(phrase) for group in previous_groups for phrase in group}
    reserved = {key(phrase) for group in held_out.values() for phrase in group}

    def available(name, phrases, held_phrases):
        keys = {key(phrase) for phrase in phrases}
        held_keys = {key(phrase) for phrase in held_phrases}
        return (all(targets.get(value, name) == name for value in keys)
                and keys.isdisjoint(reserved) and len(held_keys) == len(held_phrases)
                and all(value not in existing and value not in targets and value not in reserved and value not in keys
                        for value in held_keys))

    for spec in specs[retained:]:
        name = spec['name']
        base = spec.get('source_object', name)
        label = 'hover van' if name == 'Car' else name.lower()
        if name != 'Car' and base == 'Car':
            label = label.replace(' van', ' hover van', 1)
        if base == 'Car':
            alias = label.replace('hover van', 'flying van', 1)
        elif base == 'Road van':
            alias = 'van' if name == base else label.replace('road van', 'wheeled van', 1)
        else:
            alias = label.replace(base.lower(), ALIASES[base].lower(), 1) if base in ALIASES else f'{label} model'
        phrases = (label, with_article(label), alias, with_article(alias))
        held_phrases = (f'Show {with_article(label)}', f'{EVAL_ALIASES.get(name, alias)} in 3D')
        if inherited and not available(name, phrases, held_phrases):
            suffix = spec['id'].removeprefix('trellis-')[:8]
            label, alias = f'{label} {suffix}', f'{alias} {suffix}'
            phrases = (label, with_article(label), alias, with_article(alias))
            held_phrases = (f'Show {with_article(label)}', f'{alias} in 3D')
        if not available(name, phrases, held_phrases):
            raise ValueError(f'Short prompts for {name!r} overlap another target or prompt group')
        for group, phrase in zip(training, phrases, strict=True):
            targets[key(phrase)] = name
            group.append(phrase)
        for group, phrase in zip(('short_label', 'short_alias'), held_phrases, strict=True):
            held_out[group].append(phrase)
            reserved.add(key(phrase))
    if sum(map(len, held_out.values())) != len(reserved) or not reserved.isdisjoint(existing | targets.keys()):
        raise ValueError('Held-out short prompts overlap the training prompts or each other')
    return training, held_out
