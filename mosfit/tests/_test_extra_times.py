"""Additional epochs requested by the user."""
import os
import sys

import numpy as np

if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(__file__), '..', '..'))
    import json

    from schwimmbad import SerialPool

    import mosfit.main as main
    from mosfit.fitter import Fitter
    from mosfit.model import Model

    # Command line: every way to give an epoch ends up as the same MJD.
    seen = {}


    class FakeFitter(object):
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def fit_events(self, **kwargs):
            pass


    real, main.Fitter = main.Fitter, FakeFitter
    argv = sys.argv
    for args in (['--extra-mjds', '56201.0'], ['--extra-dates', '2012-10-01'],
                 ['--extra-jds', '2456201.5'], ['--extra-times', '56201.0']):
        sys.argv = ['mosfit', '-e', 'x.json', '-m', 'slsn', '--quiet',
                    '--no-copy-at-launch'] + args
        main.main()
        assert seen['time_unit'] == 'mjd', args
        np.testing.assert_allclose(seen['time_list'], [56201.0], err_msg=args[0])
    main.Fitter, sys.argv = real, argv

    # Data: the extra epoch lands at that MJD.
    with open(os.path.join('mosfit', 'tests', 'LSQ12dlf.json')) as f:
        data = json.load(f)


    def load(**kwargs):
        fitter = Fitter(test=True, quiet=True, exit_on_prompt=True)
        model = Model(model='slsn', data=data, test=True, fitter=fitter,
                      printer=fitter._printer, pool=SerialPool())
        assert model.load_data(data, event_name='LSQ12dlf', **kwargs)
        return model._modules['transient']._data


    out = load(time_list=[56201.0], time_unit='mjd')
    extra = np.array(out['extra_times'], dtype=float) + out['min_times']
    assert np.any(np.isclose(extra, 56201.0)), extra.min()

    del data['LSQ12dlf']['maxdate']
    try:
        load(time_list=[5.0], time_unit='phase')
    except ValueError as e:
        assert 'maxdate' in str(e)
    else:
        raise SystemExit('expected an error without `maxdate`')
    print('ok')
    sys.exit(0)
