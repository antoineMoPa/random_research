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


def short_prompt_groups(specs, previous_groups):
    training = [[], [], [], []]
    held_out = {'short_label': [], 'short_alias': []}
    targets = {}
    existing = {phrase.casefold().strip(' .?!') for group in previous_groups for phrase in group}
    for spec in specs:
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
        for group, phrase in zip(training, (label, with_article(label), alias, with_article(alias))):
            key = phrase.casefold().strip(' .?!')
            if targets.setdefault(key, name) != name:
                raise ValueError(f'Short prompt {phrase!r} identifies multiple training targets')
            group.append(phrase)
        held_out['short_label'].append(f'Show {with_article(label)}')
        held_out['short_alias'].append(f'{EVAL_ALIASES.get(name, alias)} in 3D')
    reserved = [phrase.casefold().strip(' .?!') for group in held_out.values() for phrase in group]
    if len(set(reserved)) != len(reserved) or (existing | targets.keys()).intersection(reserved):
        raise ValueError('Held-out short prompts overlap the training prompts or each other')
    return training, held_out
