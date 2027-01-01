"""UV-suppressed SED normalisation for photometry that is not time-ordered."""
import os
import sys

import numpy as np

if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(__file__), '..', '..'))
    import copy
    import json

    from schwimmbad import SerialPool

    from mosfit.fitter import Fitter
    from mosfit.model import Model

    # The likelihood must not depend on the order of the photometry list.
    for name in ('slsn', 'slsnni'):
        path = os.path.join('mosfit', 'tests', 'events', 'sim_%s.json' % name)
        with open(path) as f:
            data = json.load(f)
        shuffled = copy.deepcopy(data)
        np.random.default_rng(0).shuffle(
            list(shuffled.values())[0]['photometry'])
        models = []
        for d in (data, shuffled):
            fitter = Fitter(test=True, quiet=True, exit_on_prompt=True)
            model = Model(model=name, data=d, test=True, fitter=fitter,
                          printer=fitter._printer, pool=SerialPool())
            assert model.load_data(d, event_name=name)
            models.append(model)
        ndim = models[0].get_num_free_parameters()
        for seed in range(100):
            x = np.random.default_rng(seed).uniform(size=ndim)
            np.testing.assert_allclose(
                *[m.ln_likelihood(x) for m in models], rtol=1e-8)
    print('ok')
    sys.exit(0)
