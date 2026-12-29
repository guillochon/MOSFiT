# -*- coding: UTF-8 -*-
"""Definitions for `Fitter` class."""
import gc
import os
import time
import warnings
from collections import OrderedDict
from copy import deepcopy

import numpy as np
from astrocats.catalog.entry import ENTRY, Entry
from astrocats.catalog.model import MODEL
from astrocats.catalog.photometry import PHOTOMETRY
from astrocats.catalog.quantity import QUANTITY
from astrocats.catalog.realization import REALIZATION
from astrocats.catalog.source import SOURCE
from schwimmbad import MPIPool, MultiPool, SerialPool
from six import string_types

from mosfit.constants import BOL_MAG_BAND_LABEL
from mosfit.converter import Converter
from mosfit.fetcher import Fetcher
from mosfit.printer import Printer
from mosfit.utils import (all_to_list, entabbed_json_dump, entabbed_json_dumps,
                          flux_density_unit, frequency_unit, listify,
                          load_walkers_file, open_atomic, speak, temp_atomic,
                          write_chain_hdf5, write_json_payload,
                          write_walkers_hdf5)

from .model import Model, ensure_cwd_on_sys_path

warnings.filterwarnings("ignore")

def get_pool(method=None, max_cores=1):
    """Return a construction-time pool.

    MPI (``mpirun``) is used when a communicator with more than one rank is
    available. Local process parallelism is attached later in ``fit_data``
    via ``attach_likelihood_pool`` so model setup stays serial/spawn-safe.
    ``max_cores`` is accepted for API symmetry and is unused here.
    """
    try:
        if method == 'ultranest':
            raise ValueError('ultranest parallises with MPI already')
        return MPIPool()
    except (ImportError, ValueError):
        return SerialPool()


def _init_likelihood_worker(model_obj):
    """Install the reconstructed model in a spawned worker (Windows-safe)."""
    global model
    model = model_obj
    serial = SerialPool()
    try:
        model._pool = serial
        printer = getattr(model, '_printer', None)
        if printer is not None:
            printer._pool = serial
        modules = getattr(model, '_modules', None)
        if modules:
            for mod in modules.values():
                mod._pool = serial
    except Exception:
        pass


class LocalProcessPool(MultiPool):
    """``schwimmbad.MultiPool`` plus the ``is_master`` interface MOSFiT expects.

    Workers are spawned (Windows-compatible). Likelihood callables must be
    top-level (see ``ln_likelihood``) and the model is rebuilt via
    ``_init_likelihood_worker``.
    """

    def is_master(self):
        return True

    def is_worker(self):
        return False

    def wait(self):
        return


def attach_likelihood_pool(pool, max_cores, model_obj, method=None):
    """Attach a local process pool after the model has been built.

    MPI pools are left unchanged so ``mpirun`` still works. ``max_cores`` <= 1
    (the default) keeps the serial pool.
    """
    if method == 'ultranest':
        return pool if pool is not None else SerialPool()
    if pool is not None and getattr(pool, 'size', 0):
        return pool
    ncores = 1 if max_cores is None else int(max_cores)
    if ncores <= 1:
        return pool if pool is not None else SerialPool()
    ensure_cwd_on_sys_path()
    return LocalProcessPool(
        processes=ncores,
        initializer=_init_likelihood_worker,
        initargs=(model_obj,))


def pool_queue_size(pool):
    """Dynesty ``queue_size``: SerialPool reports size 0."""
    return max(int(getattr(pool, 'size', 0) or 0), 1)

def draw_walker(test=True, walkers_pool=[], replace=False, weights=None):
    """Draw a walker from the global model variable."""
    global model
    return model.draw_walker(test, walkers_pool, replace,
                             weights)  # noqa: F821


def draw_from_icdf(x):
    """Draw a walker from the global model variable."""
    global model
    return model.draw_from_icdf(x)  # noqa: F821


def ln_likelihood(x):
    """Return ln(likelihood) using the global model variable."""
    global model
    return model.ln_likelihood(x)  # noqa: F821


def ln_likelihood_floored(x):
    """Return ln(likelihood) using the global model variable."""
    global model
    return model.ln_likelihood_floored(x)  # noqa: F821


def ln_prior(x):
    """Return ln(prior) using the global model variable."""
    global model
    return model.ln_prior(x)  # noqa: F821


def frack(x):
    """Frack at the specified parameter combination."""
    global model
    return model.frack(x)  # noqa: F821


class Fitter(object):
    """Fit transient events with the provided model."""

    _DEFAULT_SOURCE = {SOURCE.BIBCODE: '2017arXiv171002145G'}

    def __init__(self,
                 cuda=False,
                 exit_on_prompt=False,
                 limiting_magnitude=None,
                 lynx=False,
                 lynx_wavelengths=None,
                 prefer_fluxes=False,
                 prefer_cache=False,
                 pool=None,
                 quiet=False,
                 test=False,
                 wrap_length=100,
                 max_cores=1,
                 **kwargs):
        """Initialize `Fitter` class."""
        self._max_cores = 1 if max_cores is None else int(max_cores)
        self._pool = SerialPool() if pool is None else pool
        self._printer = Printer(
            pool=self._pool,
            wrap_length=wrap_length,
            quiet=quiet,
            fitter=self,
            exit_on_prompt=exit_on_prompt)
        self._fetcher = Fetcher(test=test, printer=self._printer)

        self._cuda = cuda
        self._limiting_magnitude = limiting_magnitude
        self._lynx = lynx
        self._lynx_wavelengths = (
            None if lynx_wavelengths is None
            else np.asarray(lynx_wavelengths, dtype=float))
        self._prefer_fluxes = prefer_fluxes
        self._prefer_cache = prefer_cache
        self._quiet = quiet
        self._test = test
        self._wrap_length = wrap_length

        if self._cuda:
            try:
                import pycuda.autoinit  # noqa: F401
                import skcuda.linalg as linalg
                linalg.init()
            except ImportError:
                pass

    def _bind_max_cores(self, max_cores):
        """Apply ``fit_events`` ``max_cores``; ``None`` keeps the constructor value."""
        if max_cores is not None:
            self._max_cores = int(max_cores)

    def fit_events(self,
                   events=[],
                   models=[],
                   max_time=1000.,
                   time_list=[],
                   time_unit=None,
                   band_list=[],
                   band_systems=[],
                   band_instruments=[],
                   band_bandsets=[],
                   band_sampling_points=17,
                   iterations=10000,
                   num_walkers=None,
                   num_temps=1,
                   parameter_paths=['parameters.json'],
                   fracking=True,
                   frack_step=50,
                   burn=None,
                   post_burn=None,
                   gibbs=False,
                   slice_sampler_steps=-1,
                   live_points_per_dim=None,
                   smooth_times=-1,
                   extrapolate_time=0.0,
                   limit_fitting_mjds=False,
                   exclude_bands=[],
                   exclude_instruments=[],
                   exclude_systems=[],
                   exclude_sources=[],
                   exclude_kinds=[],
                   output_path='',
                   suffix='',
                   write=False,
                   variance_for_each=[],
                   user_fixed_parameters=[],
                   user_released_parameters=[],
                   convergence_type=None,
                   convergence_criteria=None,
                   save_full_chain=False,
                   draw_above_likelihood=False,
                   maximum_walltime=False,
                   start_time=False,
                   print_trees=False,
                   maximum_memory=np.inf,
                   speak=False,
                   return_fits=True,
                   extra_outputs=None,
                   quick_save=False,
                   walker_paths=[],
                   exit_on_prompt=False,
                   guess=True,
                   method='dynesty',
                   seed=None,
                   max_cores=None,
                   **kwargs):
        """Fit a list of events with a list of models."""
        global model
        if start_time is False:
            start_time = time.time()

        self._seed = seed
        self._bind_max_cores(max_cores)
        if seed is not None:
            np.random.seed(seed)

        self._start_time = start_time
        self._maximum_walltime = maximum_walltime
        self._maximum_memory = maximum_memory
        self._debug = False
        self._speak = speak

        self._draw_above_likelihood = draw_above_likelihood

        prt = self._printer

        event_list = listify(events)
        model_list = listify(models)

        if len(model_list) and not len(event_list):
            event_list = ['']

        if not len(event_list) and not len(model_list):
            prt.message('no_events_models', warning=True)

        # If the input is not a JSON file, assume it is either a path or that
        # it is the data from a single transient in tabular form.
        self._converter = Converter(prt, guess=guess)
        event_list = self._converter.generate_event_list(event_list)

        event_list = [x.replace('‑', '-') for x in event_list]

        entries = [[] for x in range(len(event_list))]
        ps = [[] for x in range(len(event_list))]
        lnprobs = [[] for x in range(len(event_list))]

        # Load walker data if provided a list of walker paths.
        walker_data = []

        if len(walker_paths):
            pool = get_pool(method=method)
            if pool.is_master():
                prt.message('walker_file')
                wfi = 0
                for walker_path in walker_paths:
                    if os.path.exists(walker_path):
                        prt.prt('  {}'.format(walker_path))
                        all_walker_data = load_walkers_file(walker_path)

                        # Support both the format where all data stored in a
                        # single-item dictionary (the OAC format) and the older
                        # MOSFiT format where the data was stored in the
                        # top-level dictionary.
                        if ENTRY.NAME not in all_walker_data:
                            all_walker_data = all_walker_data[list(
                                all_walker_data.keys())[0]]

                        models = all_walker_data.get(ENTRY.MODELS, [])
                        choice = None
                        if len(models) > 1:
                            model_opts = [
                                '{}-{}-{}'.format(x['code'], x['name'],
                                                  x['date']) for x in models
                            ]
                            choice = prt.prompt(
                                'select_model_walkers',
                                kind='select',
                                message=True,
                                options=model_opts)
                            choice = model_opts.index(choice)
                        elif len(models) == 1:
                            choice = 0

                        if choice is not None:
                            walker_data.extend([[
                                wfi, x[REALIZATION.PARAMETERS],
                                x.get(REALIZATION.WEIGHT)
                            ] for x in models[choice][MODEL.REALIZATIONS]])

                        for i in range(len(walker_data)):
                            if walker_data[i][2] is not None:
                                walker_data[i][2] = float(walker_data[i][2])

                        if not len(walker_data):
                            prt.message('no_walker_data')
                    else:
                        prt.message('no_walker_data')
                        raise RuntimeError
                    wfi = wfi + 1

                for rank in range(1, pool.size + 1):
                    pool.comm.send(walker_data, dest=rank, tag=3)
            else:
                walker_data = pool.comm.recv(source=0, tag=3)
                pool.wait()

            if pool.is_master():
                pool.close()

        self._event_name = 'Batch'
        self._event_path = ''
        self._event_data = {}

        pool = get_pool(method=method)
        if pool.is_master():
            fetched_events = self._fetcher.fetch(event_list)

            for rank in range(1, pool.size + 1):
                pool.comm.send(fetched_events, dest=rank, tag=0)
            pool.close()
        else:
            fetched_events = pool.comm.recv(source=0, tag=0)
            pool.wait()

        for ei, event in enumerate(fetched_events):
            if event is not None:
                self._event_name = event.get('name', 'Batch')
                self._event_path = event.get('path', '')
                if not self._event_path:
                    continue
                self._event_data = self._fetcher.load_data(event)
                if not self._event_data:
                    continue

            if model_list:
                lmodel_list = model_list
            else:
                lmodel_list = ['']

            entries[ei] = [None for y in range(len(lmodel_list))]
            ps[ei] = [None for y in range(len(lmodel_list))]
            lnprobs[ei] = [None for y in range(len(lmodel_list))]

            if (event is not None
                    and (not self._event_data
                         or ENTRY.PHOTOMETRY not in self._event_data[list(
                             self._event_data.keys())[0]])):
                prt.message('no_photometry', [self._event_name])
                continue

            for mi, mod_name in enumerate(lmodel_list):
                for parameter_path in parameter_paths:
                    pool = get_pool(method=method)
                    self._model = Model(
                        model=mod_name,
                        data=self._event_data,
                        parameter_path=parameter_path,
                        output_path=output_path,
                        wrap_length=self._wrap_length,
                        test=self._test,
                        printer=prt,
                        fitter=self,
                        pool=pool,
                        print_trees=print_trees)

                    if not self._model._model_name:
                        prt.message(
                            'no_models_avail', [self._event_name],
                            warning=True)
                        continue

                    if not event:
                        prt.message('gen_dummy')
                        self._event_name = mod_name
                        gen_args = {
                            'name': mod_name,
                            'max_time': max_time,
                            'time_list': time_list,
                            'band_list': band_list,
                            'band_systems': band_systems,
                            'band_instruments': band_instruments,
                            'band_bandsets': band_bandsets,
                            'limit_fitting_mjds': limit_fitting_mjds,
                        }
                        self._event_data = self.generate_dummy_data(**gen_args)

                    self._model.reset_unset_recommended_keys()
                    success = self._model.load_data(
                        self._event_data,
                        event_name=self._event_name,
                        smooth_times=smooth_times,
                        extrapolate_time=extrapolate_time,
                        limit_fitting_mjds=limit_fitting_mjds,
                        exclude_bands=exclude_bands,
                        exclude_instruments=exclude_instruments,
                        exclude_systems=exclude_systems,
                        exclude_sources=exclude_sources,
                        exclude_kinds=exclude_kinds,
                        time_list=time_list,
                        time_unit=time_unit,
                        band_list=band_list,
                        band_systems=band_systems,
                        band_instruments=band_instruments,
                        band_bandsets=band_bandsets,
                        band_sampling_points=band_sampling_points,
                        variance_for_each=variance_for_each,
                        user_fixed_parameters=user_fixed_parameters,
                        user_released_parameters=user_released_parameters,
                        pool=pool)

                    if success:
                        self._walker_data = walker_data

                        entry, p, lnprob = self.fit_data(
                            event_name=self._event_name,
                            method=method,
                            iterations=iterations,
                            num_walkers=num_walkers,
                            num_temps=num_temps,
                            burn=burn,
                            post_burn=post_burn,
                            fracking=fracking,
                            frack_step=frack_step,
                            gibbs=gibbs,
                            slice_sampler_steps=slice_sampler_steps,
                            live_points_per_dim=live_points_per_dim,
                            pool=pool,
                            output_path=output_path,
                            suffix=suffix,
                            write=write,
                            convergence_type=convergence_type,
                            convergence_criteria=convergence_criteria,
                            save_full_chain=save_full_chain,
                            extra_outputs=extra_outputs,
                            quick_save=quick_save)
                        if return_fits:
                            entries[ei][mi] = deepcopy(entry)
                            ps[ei][mi] = deepcopy(p)
                            lnprobs[ei][mi] = deepcopy(lnprob)

                    if pool.is_master():
                        pool.close()

                    # Remove global model variable and garbage collect.
                    try:
                        model
                    except NameError:
                        pass
                    else:
                        del (model)
                    del (self._model)
                    gc.collect()

        return (entries, ps, lnprobs)

    def fit_data(self,
                 event_name='',
                 method='dynesty',
                 iterations=None,
                 frack_step=20,
                 num_walkers=None,
                 num_temps=1,
                 burn=None,
                 post_burn=None,
                 fracking=True,
                 gibbs=False,
                 slice_sampler_steps=-1,
                 live_points_per_dim=None,
                 pool=None,
                 output_path='',
                 suffix='',
                 write=False,
                 convergence_type=None,
                 convergence_criteria=None,
                 save_full_chain=False,
                 extra_outputs=None,
                 quick_save=False):
        """Fit the data for a given event.

        Fitting performed using a combination of emcee and fracking.
        """
        if self._speak:
            speak('Fitting ' + event_name, self._speak)
        from mosfit.__init__ import __version__
        global model
        model = self._model
        prt = self._printer

        if pool is not None:
            self._pool = pool

        self._pool = attach_likelihood_pool(
            self._pool, getattr(self, '_max_cores', 1), model, method=method)
        self._model._pool = self._pool
        if self._printer is not None:
            self._printer._pool = self._pool

        if not self._pool.is_master():
            try:
                self._pool.wait()
            except (KeyboardInterrupt, SystemExit):
                pass
            return (None, None, None)

        self._method = method

        # Imported here rather than at module scope: `Ensembler` pulls in
        # `emcee`, which a rest-frame SED run has no use for. See the `lynx`
        # dependency group in `pyproject.toml`.
        from mosfit.samplers.ensembler import Ensembler
        from mosfit.samplers.nester import Nester
        from mosfit.samplers.ultranester import UltraNester

        if self._method == 'dynesty':
            self._sampler = Nester(self, model, iterations, burn, post_burn,
                                   num_walkers, convergence_criteria,
                                   convergence_type, gibbs, fracking,
                                   frack_step,
                                   live_points_per_dim=live_points_per_dim)
        elif self._method == 'ultranest' or self._method == 'ultranest-progressive':
            self._sampler = UltraNester(self, model, num_walkers=num_walkers,
                slice_sampler_steps=slice_sampler_steps, progressive=self._method == 'ultranest-progressive')
            if output_path != '':
                self._sampler._sampler_kwargs['log_dir'] = output_path
                self._sampler._sampler_kwargs['resume'] = True
        else:
            self._sampler = Ensembler(self, model, iterations, burn, post_burn,
                                      num_temps, num_walkers,
                                      convergence_criteria, convergence_type,
                                      gibbs, fracking, frack_step)

        self._sampler.run(self._walker_data)
        if self._method == 'ultranest' and self._sampler._sampler.mpi_rank != 0:
            # only run the code below with one process
            return self._sampler._sampler.comm.bcast(None, root=0)

        prt.message('constructing')

        if write:
            if self._speak:
                speak(prt._strings['saving_output'], self._speak)

        if self._event_path:
            entry = Entry.init_from_file(
                catalog=None,
                name=self._event_name,
                path=self._event_path,
                merge=False,
                pop_schema=False,
                ignore_keys=[ENTRY.MODELS],
                compare_to_existing=False)
            new_photometry = []
            for photo in entry.get(ENTRY.PHOTOMETRY, []):
                if PHOTOMETRY.REALIZATION not in photo:
                    new_photometry.append(photo)
            if len(new_photometry):
                entry[ENTRY.PHOTOMETRY] = new_photometry
        else:
            entry = Entry(name=self._event_name)

        # Accumulate all the sources and add them to each entry.
        sources = []
        for root in model._references:
            for ref in model._references[root]:
                sources.append(entry.add_source(**ref))
        sources.append(entry.add_source(**self._DEFAULT_SOURCE))
        source = ','.join(sources)

        model_setup = OrderedDict()
        for ti, task in enumerate(model._call_stack):
            task_copy = deepcopy(model._call_stack[task])
            if (task_copy['kind'] == 'parameter'
                    and task in model._parameter_json):
                task_copy.update(model._parameter_json[task])
            model_setup[task] = task_copy
        modeldict = OrderedDict([(MODEL.NAME, model._model_name),
                                 (MODEL.SETUP, model_setup),
                                 (MODEL.CODE, 'MOSFiT'),
                                 (MODEL.DATE, time.strftime("%Y/%m/%d")),
                                 (MODEL.VERSION, __version__),
                                 (MODEL.SOURCE, source)])

        self._sampler.prepare_output()

        self._sampler.append_output(modeldict)

        modelnum = entry.add_model(**modeldict)

        samples, probs, weights = self._sampler.get_samples()

        extras = OrderedDict()
        samples_to_plot = self._sampler._nwalkers

        if (isinstance(self._sampler, (Nester, UltraNester)) and
                not self._sampler._generative):
            # Nested samples carry unequal weights, so pick which ones to
            # render by resampling against them. Prior draws are already
            # equally weighted and each one is a realization the user asked
            # for, so they are kept as they are.
            icdf = np.cumsum(np.concatenate(([0.0], weights)))
            draws = np.random.rand(samples_to_plot)
            indices = np.searchsorted(icdf, draws) - 1
        else:
            indices = list(range(samples_to_plot))

        ri = 0
        selected_extra = False
        lynx_seds = []
        lynx_wavelengths = None
        lynx_phases = None
        for xi, x in enumerate(samples):
            ri = ri + 1
            prt.message(
                'outputting_walker', [ri, len(samples)],
                inline=True,
                min_time=0.2)
            if xi in indices:
                output = model.run_stack(x, root='output')
                if self._lynx and 'lynx_seds' in output:
                    if lynx_wavelengths is None:
                        lynx_wavelengths = np.asarray(
                            output['lynx_wavelengths'], dtype=float)
                        lynx_phases = np.asarray(
                            output['lynx_phases'], dtype=float)
                    lynx_seds.append(
                        np.asarray(output['lynx_seds'], dtype=float))
                if extra_outputs is not None:
                    if not extra_outputs and not selected_extra:
                        extra_options = list(output.keys())
                        prt.message('available_keys')
                        for opt in extra_options:
                            prt.prt('- {}'.format(opt))
                        selected_extra = True
                    for key in extra_outputs:
                        new_val = output.get(key, [])
                        new_val = all_to_list(new_val)
                        extras.setdefault(key, []).append(new_val)
                valid_out = output.get('valid_mask', None)
                if valid_out is not None:
                    valid_out = np.asarray(valid_out, dtype=bool)
                n_times = len(output['times'])
                for i in range(n_times):
                    if not np.isfinite(output['model_observations'][i]):
                        continue
                    if (valid_out is not None and len(valid_out) == n_times
                            and not valid_out[i]):
                        continue
                    photodict = {
                        PHOTOMETRY.TIME:
                        output['times'][i] + output['min_times'],
                        PHOTOMETRY.MODEL: modelnum,
                        PHOTOMETRY.SOURCE: source,
                        PHOTOMETRY.REALIZATION: str(ri)
                    }
                    if output['observation_types'][i] == 'magnitude':
                        bol_mag_row = (
                            output['bands'][i] == BOL_MAG_BAND_LABEL)
                        if bol_mag_row:
                            photodict['mbol'] = output[
                                'model_observations'][i]
                            photodict['e_mbol'] = output[
                                'model_variances'][i]
                        else:
                            photodict[PHOTOMETRY.BAND] = output[
                                'bands'][i]
                            photodict[PHOTOMETRY.MAGNITUDE] = (
                                output['model_observations'][i])
                            photodict[PHOTOMETRY.E_MAGNITUDE] = (
                                output['model_variances'][i])
                    elif output['observation_types'][i] == 'magcount':
                        if output['model_observations'][i] == 0.0:
                            continue
                        photodict[PHOTOMETRY.BAND] = output['bands'][i]
                        photodict[PHOTOMETRY.
                                  COUNT_RATE] = output['model_observations'][i]
                        photodict[PHOTOMETRY.
                                  E_COUNT_RATE] = output['model_variances'][i]
                        photodict[PHOTOMETRY.MAGNITUDE] = -2.5 * np.log10(
                            output['model_observations']
                            [i]) + output['all_zeropoints'][i]
                        photodict[PHOTOMETRY.E_UPPER_MAGNITUDE] = 2.5 * (
                            np.log10(output['model_observations'][i] +
                                     output['model_variances'][i]) - np.log10(
                                         output['model_observations'][i]))
                        if (output['model_variances'][i] >
                                output['model_observations'][i]):
                            photodict[PHOTOMETRY.UPPER_LIMIT] = True
                        else:
                            photodict[PHOTOMETRY.E_LOWER_MAGNITUDE] = 2.5 * (
                                np.log10(output['model_observations'][i]) -
                                np.log10(output['model_observations'][i] -
                                         output['model_variances'][i]))
                    elif output['observation_types'][i] == 'fluxdensity':
                        photodict[PHOTOMETRY.FREQUENCY] = output[
                            'frequencies'][i] * frequency_unit('GHz')
                        photodict[PHOTOMETRY.FLUX_DENSITY] = output[
                            'model_observations'][i] * flux_density_unit('µJy')
                        photodict[PHOTOMETRY.E_LOWER_FLUX_DENSITY] = (
                            photodict[PHOTOMETRY.FLUX_DENSITY] -
                            (10.0**
                             (np.log10(photodict[PHOTOMETRY.FLUX_DENSITY]) -
                              output['model_variances'][i] / 2.5)) *
                            flux_density_unit('µJy'))
                        photodict[PHOTOMETRY.E_UPPER_FLUX_DENSITY] = (
                            10.0**(np.log10(photodict[PHOTOMETRY.FLUX_DENSITY])
                                   + output['model_variances'][i] / 2.5) *
                            flux_density_unit('µJy') -
                            photodict[PHOTOMETRY.FLUX_DENSITY])
                        photodict[PHOTOMETRY.U_FREQUENCY] = 'GHz'
                        photodict[PHOTOMETRY.U_FLUX_DENSITY] = 'µJy'
                    elif output['observation_types'][i] == 'countrate':
                        photodict[PHOTOMETRY.
                                  COUNT_RATE] = output['model_observations'][i]
                        photodict[PHOTOMETRY.E_LOWER_COUNT_RATE] = (
                            photodict[PHOTOMETRY.COUNT_RATE] -
                            (10.0**(np.log10(photodict[PHOTOMETRY.COUNT_RATE])
                                    - output['model_variances'][i] / 2.5)))
                        photodict[PHOTOMETRY.E_UPPER_COUNT_RATE] = (
                            10.0**(np.log10(photodict[PHOTOMETRY.COUNT_RATE]) +
                                   output['model_variances'][i] / 2.5) -
                            photodict[PHOTOMETRY.COUNT_RATE])
                        photodict[PHOTOMETRY.U_COUNT_RATE] = 's^-1'
                    elif output['observation_types'][i] == 'luminosity':
                        photodict['luminosity'] = float(
                            output['model_observations'][i])
                        photodict['e_luminosity'] = float(
                            output['model_variances'][i])
                    if ('model_upper_limits' in output
                            and output['model_upper_limits'][i]):
                        photodict[PHOTOMETRY.UPPER_LIMIT] = bool(
                            output['model_upper_limits'][i])
                    if self._limiting_magnitude is not None:
                        photodict[PHOTOMETRY.SIMULATED] = True
                    if 'telescopes' in output and output['telescopes'][i]:
                        photodict[
                            PHOTOMETRY.TELESCOPE] = output['telescopes'][i]
                    if 'systems' in output and output['systems'][i]:
                        photodict[PHOTOMETRY.SYSTEM] = output['systems'][i]
                    if 'bandsets' in output and output['bandsets'][i]:
                        photodict[PHOTOMETRY.BAND_SET] = output['bandsets'][i]
                    if 'instruments' in output and output['instruments'][i]:
                        photodict[
                            PHOTOMETRY.INSTRUMENT] = output['instruments'][i]
                    if 'modes' in output and output['modes'][i]:
                        photodict[PHOTOMETRY.MODE] = output['modes'][i]
                    entry.add_photometry(
                        compare_to_existing=False,
                        check_for_dupes=False,
                        **photodict)
            else:
                output = model.run_stack(x, root='objective')

            parameters = OrderedDict()
            derived_keys = set()
            pi = 0
            for ti, task in enumerate(model._call_stack):
                # if task not in model._free_parameters:
                #     continue
                if model._call_stack[task]['kind'] != 'parameter':
                    continue
                paramdict = OrderedDict(
                    (('latex', model._modules[task].latex()),
                     ('log', model._modules[task].is_log())))
                if task in model._free_parameters:
                    poutput = model._modules[task].process(
                        **{'fraction': x[pi]})
                    value = list(poutput.values())[0]
                    paramdict['value'] = value
                    paramdict['fraction'] = x[pi]
                    pi = pi + 1
                else:
                    if output.get(task, None) is not None:
                        paramdict['value'] = output[task]
                parameters.update({model._modules[task].name(): paramdict})
                # Dump out any derived parameter keys
                derived_keys.update(model._modules[task].get_derived_keys())

            for key in list(sorted(list(derived_keys))):
                if (output.get(key, None) is not None
                        and key not in parameters):
                    parameters.update({key: {'value': output[key]}})

            realdict = {REALIZATION.PARAMETERS: parameters}
            if probs is not None:
                realdict[REALIZATION.SCORE] = str(probs[xi])
            else:
                realdict[REALIZATION.SCORE] = str(
                    ln_likelihood(x) + ln_prior(x))
            realdict[REALIZATION.ALIAS] = str(ri)
            realdict[REALIZATION.WEIGHT] = str(weights[xi])
            entry[ENTRY.MODELS][0].add_realization(
                check_for_dupes=False, **realdict)
        prt.message('all_walkers_written', inline=True)

        entry.sanitize()
        oentry = {self._event_name: entry._ordered(entry)}

        if output_path and not os.path.exists(output_path):
            os.makedirs(output_path)

        if not os.path.exists(model.get_products_path()):
            os.makedirs(model.get_products_path())

        if write:
            prt.message('writing_complete')
            if not quick_save:
                walkers_path = os.path.join(
                    model.get_products_path(), 'walkers.h5')
            else:
                walkers_path = os.path.join(
                    model.get_products_path(),
                    self._event_name + '_walkers' +
                    (('_' + suffix) if suffix else '') + '.h5')
            write_walkers_hdf5(walkers_path, oentry)

            if self._lynx:
                self.write_lynx_output(
                    model, lynx_seds, lynx_phases, lynx_wavelengths,
                    samples, suffix=suffix, quick_save=quick_save)

            if save_full_chain:
                prt.message('writing_full_chain')
                my_chain = np.array(
                    self._sampler._all_chain, copy=True, order='C')
                pi = 0
                param_names = []
                for ti, task in enumerate(model._call_stack):
                    if model._call_stack[task]['kind'] != 'parameter':
                        continue
                    if task in model._free_parameters:
                        poutput = model._modules[task].process(
                            **{'fraction': my_chain[:, :, :, pi]})
                        value = list(poutput.values())[0]
                        my_chain[:, :, :, pi] = value
                        param_names.append(task)
                        pi = pi + 1
                if not quick_save:
                    chain_path = os.path.join(
                        model.get_products_path(), 'chain.h5')
                else:
                    chain_path = os.path.join(
                        model.get_products_path(),
                        self._event_name + '_chain' +
                        (('_' + suffix) if suffix else '') + '.h5')
                write_chain_hdf5(chain_path, my_chain, param_names)

            if extra_outputs is not None:
                prt.message('writing_extras')
                if not quick_save:
                    extras_payload = entabbed_json_dumps(
                        extras, separators=(',', ':'))
                    with open_atomic(
                            os.path.join(
                                model.get_products_path(), 'extras.json'),
                            'w') as fextra:
                        write_json_payload(fextra, extras_payload)
                else:
                    with open_atomic(os.path.join(model.get_products_path(),
                                    self._event_name + '_extras' +
                                    (('_' + suffix) if suffix else '') + '.json'),
                                'w') as feven:
                        entabbed_json_dump(extras, feven, separators=(',', ':'))

        if self._method == 'ultranest': #and self._sampler._sampler.mpi_size > 1:
            # send results to other MPI processes (above)
            self._sampler._sampler.comm.bcast((entry, samples, probs), root=0)
        if isinstance(self._pool, LocalProcessPool):
            try:
                self._pool.close()
                self._pool.join()
            except Exception:
                pass
        return (entry, samples, probs)

    def nester(self):
        """Use nested sampling to determine posteriors."""
        pass

    def write_lynx_output(self, model, seds, phases, wavelengths, samples,
                          suffix='', quick_save=False):
        """Write rest-frame SEDs and a parameter manifest to ``products``.

        The HDF5 payload is deliberately flat — one ``(n_realization, n_phase,
        n_wave)`` block plus the grids and the unit-cube coordinates that
        produced it — so that a training pipeline can read it without knowing
        anything about MOSFiT's catalog schema.
        """
        import h5py

        from mosfit.__init__ import __version__

        prt = self._printer
        if not seds:
            prt.message('lynx_no_seds', warning=True)
            return

        products = model.get_products_path()
        stem = (self._event_name + '_lynx' +
                (('_' + suffix) if suffix else '')) if quick_save else 'lynx'
        seds_path = os.path.join(products, stem + '_seds.h5')
        manifest_path = os.path.join(products, stem + '_manifest.json')

        block = np.asarray(seds, dtype=np.float64)
        fractions = np.asarray(samples, dtype=np.float64)
        free_names = list(model.free_parameter_names())

        prt.message('writing_lynx', [seds_path])
        with temp_atomic(suffix='.h5', dir=os.path.abspath(products)) as tmp:
            with h5py.File(tmp, 'w') as hf:
                ds = hf.create_dataset(
                    'seds', data=block, compression='gzip',
                    compression_opts=4)
                ds.attrs['units'] = 'nJy'
                ds.attrs['frame'] = 'rest'
                ds.attrs['reference_distance_pc'] = 10.0
                ds.attrs['axes'] = 'realization, phase, wavelength'
                ds = hf.create_dataset('phases', data=np.asarray(
                    phases, dtype=np.float64))
                ds.attrs['units'] = 'days since explosion'
                ds = hf.create_dataset('wavelengths', data=np.asarray(
                    wavelengths, dtype=np.float64))
                ds.attrs['units'] = 'Angstrom'
                ds.attrs['frame'] = 'rest'
                hf.create_dataset('fractions', data=fractions)
                hf.create_dataset(
                    'free_parameter_names',
                    data=np.array(free_names, dtype='S'))
                hf.attrs['model'] = model._model_name
                hf.attrs['mosfit_version'] = __version__
            if os.path.isfile(seds_path):
                os.remove(seds_path)
            os.rename(tmp, seds_path)

        manifest = OrderedDict([
            ('model', model._model_name),
            ('mosfit_version', __version__),
            ('flux_units', 'nJy'),
            ('wavelength_units', 'Angstrom'),
            ('phase_units', 'days since explosion'),
            ('frame', 'rest'),
            ('reference_distance_pc', 10.0),
            ('minwave', model.minwave()),
            ('maxwave', model.maxwave()),
            ('minphase', model.minphase()),
            ('maxphase', model.maxphase()),
            ('free_parameter_names', free_names),
            ('parameters', model.parameter_manifest()),
        ])
        with open_atomic(manifest_path, 'w') as f:
            entabbed_json_dump(manifest, f, separators=(',', ':'))

    def generate_dummy_data(self,
                            name,
                            max_time=1000.,
                            time_list=[],
                            band_list=[],
                            band_systems=[],
                            band_instruments=[],
                            band_bandsets=[],
                            limit_fitting_mjds=False):
        """Generate simulated data based on priors.

        Without a real event file, photometry times must sit in the same units
        the transient module expects. If ``--limit-fitting-mjds`` is set, dummy
        points use that MJD window; otherwise times are 0–``max_time`` days.
        """
        # Just need 2 plot points for beginning and end.
        plot_points = 2

        tl = listify(time_list)
        if (limit_fitting_mjds is not False and limit_fitting_mjds is not None
                and len(listify(limit_fitting_mjds)) >= 2):
            lf = listify(limit_fitting_mjds)
            lo, hi = float(lf[0]), float(lf[1])
            base_times = list(np.linspace(lo, hi, plot_points))
        else:
            if max_time in (None, ''):
                max_time = 1000.
            base_times = list(np.linspace(0.0, float(max_time), plot_points))

        times = list(sorted(set(base_times + tl)))
        band_list_all = ['V'] if len(band_list) == 0 else band_list
        times = np.repeat(times, len(band_list_all))

        # Create lists of systems/instruments if not provided.
        if isinstance(band_systems, string_types):
            band_systems = [band_systems for x in range(len(band_list_all))]
        if isinstance(band_instruments, string_types):
            band_instruments = [
                band_instruments for x in range(len(band_list_all))
            ]
        if isinstance(band_bandsets, string_types):
            band_bandsets = [band_bandsets for x in range(len(band_list_all))]
        if len(band_systems) < len(band_list_all):
            rep_val = '' if len(band_systems) == 0 else band_systems[-1]
            band_systems = band_systems + [
                rep_val for x in range(len(band_list_all) - len(band_systems))
            ]
        if len(band_instruments) < len(band_list_all):
            rep_val = '' if len(
                band_instruments) == 0 else band_instruments[-1]
            band_instruments = band_instruments + [
                rep_val
                for x in range(len(band_list_all) - len(band_instruments))
            ]
        if len(band_bandsets) < len(band_list_all):
            rep_val = '' if len(band_bandsets) == 0 else band_bandsets[-1]
            band_bandsets = band_bandsets + [
                rep_val
                for x in range(len(band_list_all) - len(band_bandsets))
            ]

        bands = [i for s in [band_list_all for x in times] for i in s]
        systs = [i for s in [band_systems for x in times] for i in s]
        insts = [i for s in [band_instruments for x in times] for i in s]
        bsets = [i for s in [band_bandsets for x in times] for i in s]

        data = {name: {'photometry': []}}
        for ti, tim in enumerate(times):
            band = bands[ti]
            if isinstance(band, dict):
                band = band['name']

            photodict = {
                'time': tim,
                'band': band,
                'magnitude': 0.0,
                'e_magnitude': 0.0
            }
            if systs[ti]:
                photodict['system'] = systs[ti]
            if insts[ti]:
                photodict['instrument'] = insts[ti]
            if bsets[ti]:
                photodict['bandset'] = bsets[ti]
            data[name]['photometry'].append(photodict)

        return data
