'''
Per-iteration namelist overrides (`extraOptions_special`, `allocation_special`): dicts keyed by
an iteration selector, merged on top of the baseline value for the iteration being evaluated.
Per-radius overrides (`extraOptions_radial`): dicts keyed by a radius selector, turned into the
one-value-per-radius lists that SIMtools.modifyInputs picks by radius index.
Selector syntax and examples live in templates/namelist.portals.yaml.
'''

from mitim_tools.misc_tools.LOGtools import printMsg as print


class IterationSelector:
    '''A spec key: "N" (exact), ">N", ">=N", "<N", "<=N".'''

    COMPARISONS = (
        (">=", lambda a, b: a >= b),
        ("<=", lambda a, b: a <= b),
        (">",  lambda a, b: a >  b),
        ("<",  lambda a, b: a <  b),
    )

    @classmethod
    def is_range(cls, key):
        return any(str(key).strip().startswith(op) for op, _ in cls.COMPARISONS)

    @classmethod
    def matches(cls, key, iteration, label="CGYRO *_special"):
        '''Malformed keys never match and print a warning.'''
        key = str(key).strip()
        # PORTALS sources the evaluation number from the Dakota-style filename: a string in the
        # Execution phase, an int during the SR initializer.
        try:
            iteration = int(iteration)
        except (TypeError, ValueError):
            print(f"\t- [{label}] Non-integer evaluation number {iteration!r}; no per-iteration override applied", typeMsg='w')
            return False

        for op, cmp in cls.COMPARISONS:
            if key.startswith(op):
                try:
                    return cmp(iteration, int(key[len(op):].strip()))
                except ValueError:
                    print(f"\t- [{label}] Malformed spec key {key!r}; ignoring", typeMsg='w')
                    return False
        try:
            return iteration == int(key)
        except ValueError:
            print(f"\t- [{label}] Malformed spec key {key!r}; expected integer or comparison (e.g. '5', '>5'); ignoring", typeMsg='w')
            return False


class PerIterOverrides:
    '''
    One `*_special` spec. Range keys are applied first and exact-integer keys last, so "5" wins
    over ">4" for iteration 5.
    '''

    def __init__(self, spec, legacy_spec=None, label="extraOptions_special"):
        self.label = f"CGYRO {label}"
        if not spec and legacy_spec:
            legacy_name = label.replace("_special", "_first")
            print(
                f"\t- [{self.label}] `{legacy_name}` is deprecated; treating as "
                f"`{label}: {{\"0\": ...}}`. Please update your namelist.",
                typeMsg='w',
            )
            spec = {"0": legacy_spec}
        self.spec = spec or {}

    @classmethod
    def from_run_options(cls, run_options, name):
        '''`<name>_special`, falling back to the retired `<name>_first` alias.'''
        run_options = run_options or {}
        return cls(run_options.get(f"{name}_special"), run_options.get(f"{name}_first"), label=f"{name}_special")

    def merge(self, baseline, iteration):
        '''
        The overrides matching `iteration` on top of `baseline`, as a NEW dict: the shared
        namelist dict is never mutated and never handed back by reference (PORTALS re-reads
        the namelist every iteration, so a leak would carry overrides forward).

        A None baseline with no match stays None, so the callee still applies its own default
        (SIMtools.run only sizes the allocation itself when `allocation is None`).
        '''
        matched, merged = [], dict(baseline) if baseline else {}

        for wanted_range in (True, False):
            for key in self.spec:
                if IterationSelector.is_range(key) is not wanted_range:
                    continue
                if not IterationSelector.matches(key, iteration, label=self.label):
                    continue
                matched.append(str(key))
                merged.update(self.spec[key] or {})

        if not matched:
            return None if baseline is None else dict(baseline)

        self._announce(matched, baseline, merged, iteration)
        return merged

    def _announce(self, matched, baseline, merged, iteration):
        baseline = baseline or {}
        added = {k: merged[k] for k in sorted(set(merged) - set(baseline))}
        changed = {k: merged[k] for k in sorted(k for k in merged if k in baseline and baseline[k] != merged[k])}
        print(
            f"\n- [{self.label}] Iteration {iteration}: overrides from keys {matched} "
            f"-> added {added}, changed {changed}",
            typeMsg='i',
        )


class RadialOverrides:
    '''
    One `extraOptions_radial` spec: {"roa>=0.85": {"MAX_TIME": 300}, "rho<0.4": {...}}. A key is a
    coordinate ("roa" = r/a or "rho" = normalized toroidal flux), a comparison (>=, <=, >, <) and a
    value. Keys are applied in the order written, so a later one wins where two match.
    '''

    COORDINATES = ("roa", "rho")

    def __init__(self, spec, label="extraOptions_radial"):
        self.label = label
        self.spec = spec or {}

    def mask(self, key, coordinates):
        '''Which radii the key selects. A malformed key raises: a silently ignored one would run
        the radius with the baseline and nobody would notice.'''
        text = str(key).replace(" ", "")
        name = next((c for c in self.COORDINATES if text.startswith(c)), None)
        for op, cmp in IterationSelector.COMPARISONS:
            if name is not None and text[len(name):].startswith(op):
                threshold = float(text[len(name) + len(op):])
                return [cmp(x, threshold) for x in coordinates[name]]
        raise ValueError(f"[{self.label}] Malformed key {key!r}; expected e.g. 'roa>=0.85' or 'rho<0.4'")

    def merge(self, baseline, rho, roa):
        '''
        `baseline` (the extraOptions of this evaluation) with every overridden option expanded to
        a list with one value per radius, as a NEW dict. An overridden option needs a baseline
        value (scalar or list) for the radii the keys do not select.
        '''
        merged = dict(baseline) if baseline else {}
        coordinates = {"rho": list(rho), "roa": list(roa)}

        for key, overrides in self.spec.items():
            selected = self.mask(key, coordinates)
            if not any(selected):
                print(f"\t- [{self.label}] Key {key!r} selects no radius (r/a = {[round(x, 4) for x in roa]})", typeMsg='w')
                continue
            for option, value in (overrides or {}).items():
                if option not in merged:
                    raise ValueError(f"[{self.label}] {option} is overridden by {key!r} but has no value in extraOptions for the other radii")
                current = merged[option]
                per_radius = list(current) if isinstance(current, (list, tuple)) else [current] * len(selected)
                merged[option] = [value if hit else old for hit, old in zip(selected, per_radius)]
            print(f"\t- [{self.label}] {key!r} -> " + ", ".join(f"{o} = {merged[o]}" for o in (overrides or {})), typeMsg='i')

        return merged
