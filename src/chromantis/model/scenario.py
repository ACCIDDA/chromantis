"""One scenario dataclass for the forecasting model, with a self-describing string codec.

A scenario string is `key=value` tokens joined by `,`, one token per field that differs
from `Scenario()`'s default, in any order:

    >>> Scenario(width=32).scenario_string
    'width=32'
    >>> Scenario.from_string('width=32') == Scenario(width=32)
    True

Consequences, all intentional (see docs/architecture.md):
- A string only ever needs to name what differs from the default. Two strings
  naming the same non-default fields are equal regardless of token order.
- Adding a new dataclass field never breaks an existing saved string; the
  string simply doesn't mention it, so it takes its default.
- A typo in an enum-like field's value still raises (`CODES`), rather than
  silently becoming a new dataclass field, because unknown keys are rejected
  and known enum keys are checked against a fixed value set.

History. 2026-10-08: every submitted model (System2, B7) and every experiment since B3
used one training route, the former "pilot" route (`experiment/fit.py`); the other routes and
their fields were deleted. The same day and on 2026-10-09 (review) the confusing names were
replaced: `pilot_method` (one field bundling three choices) became `history_source`,
`history_correction` and `reconstruction_labels`; `pilot_nowcaster` became
`corrector_examples` + `corrector_model`; `evaluation_vintaging` -> `evaluation_inputs`;
`revision_*`/`vintage_seasons` -> `error_*`; `evaluation_replicates` -> `evaluation_draws`;
`nowcast_weeks` -> `reconstruction_weeks`; `nowcast_noise*` -> `correction_noise*`; and the
forecast-time view became a recipe field, `forecast_view`. On 2026-10-09 the stored strings of
the B7 experiments (folds, production fits, operational forecasts) and of the System2
production fits were rewritten to these names and the translation code was removed (user
decision): strings with old names now raise "Unknown scenario field". Older experiments
are history, kept as reports. The model choices A-F are explained in
docs/reference/model-choices.md.

2026-10-09: targets, model inputs, horizons, folds and evaluation moved to required
problem/dataset specifications. Scenario now contains only model and training choices.
Old strings containing task fields intentionally fail instead of taking a legacy path.
"""
from dataclasses import dataclass, fields
import hashlib

# Enum-like string fields: a fixed set of legal values, so a typo raises instead
# of silently becoming a new field the way an unconstrained string would.
CODES = {
    'reporting_method': {'local_log', 'calendar_log', 'local_additive', 'synchronous_log', 'phase_log', 'synchronous_phase_log'},
    'input_normalization': {'none', 'b0', 'count', 'proportion'},
    'validation_calendar': {'season', 'b0'},
    'count_transform': {'raw', 'rate', 'sqrt', 'fourth_root', 'log1p'},
    'ed_transform': {'linear', 'logit', 'fourth_root'},
    'loss_weights': {'objective', 'admissions_only', 'ed_only'},
    'signal_features': {'none', 'multiscale', 'smooth_multiscale'},
    'covariate_encoder': {'raw', 'smooth', 'summary', 'shared', 'growth'},
    'encoder': {'mlp', 'conv', 'multiscale_conv', 'gru', 'attention', 'series_mlp', 'series_mixer'},
    'history_source': {'finalized', 'reported', 'artificial'},
    'forecast_view': {'raw', 'corrected', 'half'},
    'error_scope': {'all', 'early_actual'},
    'error_signals': {'all', 'admissions', 'targets'},
    'corrector_examples': {'synthetic', 'real', 'synthetic_then_real'},
    'corrector_model': {'tree', 'mlp'},
    'ili_training': {'none', 'pretrain', 'joint'},
    'ili_series': {'values', 'matched', 'positivity', 'plus', 'types',
                   'modern_pair', 'lab_pair', 'matched_lab_pair', 'matched_rate_pair',
                   'winter_pair', 'varied_pair', 'async_pair'},
    'error_seasons': {'latest', 'all'},
    'training_window': {'all', 'recent2', 'last2'},
    'ili_units': {'own', 'flu_scaled'},
    'spatial': {'neighbors', 'neighbors_us', 'adaptive_neighbors_us', 'distance', 'gravity', 'none', 'pooled', 'attention', 'state_attention', 'region_attention', 'pathogen_spatial', 'target_spatial', 'joint_location_target', 'national_broadcast', 'gated_pool'},
    'heads': {'shared', 'state_us'},
    'decoder': {'legacy', 'residual2', 'quantile', 'quantile_small', 'growth'},
    'shared_wave': {'none', 'instant', 'lagged', 'lagged_drift'},
    'noise': {'global', 'local'},
    'us_error': {'none', 'shared_factor'},
    'head_sharing': {'shared', 'pathogen', 'target'},
    'fit_partition': {'all', 'pathogen', 'target'},
    'autoencoder_corpus': {'ili', 'pathogens', 'ili_pathogens'},
    'autoencoder_pretrain_task': {'reconstruct', 'forecast', 'both'},
    'latent_model': {'fixed', 'cvae'},
    'season_trace': {'none', 'ordered', 'average'},
    'continuations': {'none', 'prefix', 'paths'},
    'path_basis': {'levels', 'increments', 'acceleration'},
    'release_unit': {'count', 'proportion', 'all'},
    'wave_scale': {'none', 'admissions', 'ed', 'joint', 'independent',
                   'symmetric_admissions', 'symmetric_ed', 'symmetric_joint'},
    'empty_anchor': {'default', 'scale', 'ed'},
}

# One line per field for the generated key `docs/reference/scenario.md`,
# taken from the design docs and code; where the meaning is longer than a
# line the entry points to the document that defines it.
MEANING = {
    'save_samples': 'Retain joint forecast paths for single-Hub turning-point diagnostics; no effect on fitting.',
    'shared_wave': 'One sampled log-activity curve for an ED/admissions pair; admissions respond instantly, through a learned causal 0–2 week mixture, or with that mixture and bounded severity drift.',
    'history_source': 'Choice A1, where the network\'s training histories come from: final reference histories '
                      '(finalized), actual archived Wednesday reports (reported), or final histories made preliminary '
                      'with artificial reporting errors (artificial; choices B and C). Was part of pilot_method.',
    'history_correction': 'Choice A2: correct the artificial training histories with the cross-fitted correction model '
                          '(choice D) before the network learns from them (was pilot_method=two_stage/corrected).',
    'reconstruction_labels': 'Choice A3: also learn the final values of the last reconstruction_weeks context weeks '
                             '(was pilot_method=joint). Labels, not inputs.',
    'forecast_view': 'Choice F, how the fitted pair is used at forecast time, part of the recipe: inputs as given (raw), '
                     'newest weeks corrected by the fold\'s correction model (corrected), or the 50/50 mixture of those two '
                     'forecast distributions (half). Ranking and production use this view; the others are diagnostics.',
    'corrector_examples': 'Choice D, what the correction trees (the nowcaster) learn from: artificial errors paired with '
                          'final values (synthetic), real archived reports paired with their mature values (real), or '
                          'synthetic pretraining then real (synthetic_then_real, MLP only). Was pilot_nowcaster.',
    'corrector_model': 'Correction model: gradient-boosted trees (tree) or a residual MLP (mlp). Was pilot_nowcaster.',
    'network_coverage': 'Whether the network also reads the hospital-coverage covariates (hosprep_*); 0 keeps them for the '
                        'correction trees only (19 Nov 2026: coverage made the trees more accurate but some networks worse).',
    'input_set': 'Named target-history input set declared by the dataset specification.',
    'error_seasons': 'Choice B: archived seasons supplying artificial reporting errors and real correction pairs: latest permitted training season, or every archived training season with recency weights 1, 1/2, 1/4.',
    'actual_share': 'Probability a training episode uses the actual archived report (finalized fill where none) instead of an artificial-error draw.',
    'correction_realizations': 'Independent artificial-report-then-correction realizations per training episode; one is drawn per minibatch.',
    'uncorrected_share': 'Probability a corrected-history training episode is shown uncorrected instead (robustness to correction failure).',
    'correction_noise': 'Scale of sampled out-of-fold correction residuals added to corrected admissions; 0 = point correction. Evaluation uses 16 sampled histories per issuance.',
    'correction_noise_train': 'Also add sampled correction residuals to corrected training histories each minibatch.',
    'reconstruction_weeks': 'joint only: recent context weeks whose final values are reconstruction labels.',
    'path_loss_weight': 'Sampled models: weight of the energy score of each location\'s whole future path of log(1 + admissions), or native proportions for proportion-only problems, '
                        '(observed weeks only, divided by the square root of their number), so draws learn realistic joint paths (2026-10-11).',
    'peak_loss_weight': 'Sampled models: weight of the fair CRPS of each path\'s peak size (maximum log(1 + admissions) over the '
                        'observed future weeks) plus the fair CRPS of its soft peak week (softmax-weighted week position / horizons).',
    'first_peak_share': 'Fraction of peak size and timing loss allocated to the first four forecast weeks when observed.',
    'peak_log_loss_weight': 'Sampled models: weight of negative log probability of the true future peak week, '
                            'using the mean softmax over sampled log-count paths; tied or missing peaks are excluded.',
    'log_loss_weight': 'Weight of an extra weekly admission loss (the trained admission targets) on the log(1 + count) scale, added to the native-scale loss.',
    'extra_log_weight': 'Training-only additional log count score on future horizons, leaving early stopping unchanged.',
    'excess_weeks': 'Floor forecasts and observations in the additional score at the visible mean over this many recent weeks. Zero scores the full range.',
    'covariate_dropout': 'Probability a training episode has all covariates (e.g. Kinsa) hidden.',
    'training_target_lag': 'Hide this many most recent target-history weeks during fitting and inner validation; future prediction labels, covariates, and evaluation inputs are unchanged.',
    'release_dropout': 'Training probability per episode of withholding the newest reports across all locations.',
    'release_unit': 'Which newest reports to hide together during release dropout: counts, proportions or both.',
    'long_outages': 'When withholding reports, hide either the entire history or the latest one to six weeks with equal probability.',
    'uniform_outages': 'During training, sample the number of missing weeks uniformly from one through the full history.',
    'ed_delay': 'Training probability of one extra week of ED delay across all locations, beyond any common release gap.',
    'empty_anchor': 'When no admissions are visible, start from the usual constant, 20% of the fit-only Q95, or the latest visible ED share scaled by the ratio of fit-only Q95s.',
    'training_window': 'all = every non-held-out season; recent2 = two preceding seasons; last2 = latest two permitted non-held-out seasons (nested removal of oldest training season).',
    'stress_views': 'Also evaluate delayed-admission and covariate-missing input views of the same fitted model.',
    'ili_units': 'Own-source ILI proportions or auxiliary flu-head pseudo-tasks rescaled by fitting-only modern Q95 / historical ILI Q95.',
    'ili_steps': 'Historical forecasting pretraining updates; each uses 64 auxiliary examples (series models) or batch_size historical panel episodes (flu MLP).',
    'correction_weeks': 'Recent admissions ages corrected by the nowcaster, clipped to lookback.',
    'correction_ed': 'Also fit/apply report-to-mature ED correction on the recent correction_weeks, restricted to allowed input channels; future labels unchanged.',
    'correction_penalty': 'Ridge penalty of the correction trees\' linear leaves.',
    'correction_strength': 'Multiplier of the fitted correction, 1 = full.',
    'error_scope': 'Apply artificial reporting errors in all training seasons, or early two with actual/proxy recent-season reports.',
    'error_signals': 'Choice C: admissions perturbs counts only; targets also perturbs ED but keeps covariates unchanged; all perturbs both targets and covariates.',
    'error_reference': 'Choice B: prescribed reporting-error season for training errors and prescribed evaluation '
                       'inputs, independent of the held-out epidemic season; empty = the fold\'s own seasons.',
    'ed_pretrain_steps': 'MLP pretraining updates on the ED-derived pseudo admissions panel (weeks where the admission target is '
                         'unobserved but its ED share is, scaled per location by fit-only Q95 ratio; 0 = off; 2026-10-14).',
    'ili_training': 'No historical transfer, forecasting pretraining, or joint forecasting on the pinned pre-2022 ILI archive.',
    'ili_path': 'Auxiliary pretraining dataset; its hash is pinned by the experiment manager.',
    'ili_series': 'Historical or simulated curves for pretraining. Pair modes use temporary heads to predict each source in its own units.',
    'ili_weight': 'Historical ILI loss weight for joint training after within-history normalization.',
    'growth_anchor': 'Add damped observed two-week transformed growth to the level anchor.',
    'reporting_method': 'Donor matching of artificial reporting errors; see dataset/reporting_error.py.',
    'reporting_probability': 'Probability a training episode receives artificial reporting errors.',
    'reporting_min_windows': 'Minimum number of eligible archived windows required in the reporting-error bank.',
    'reporting_random_strength': 'Scale each drawn error window by a uniform(0, 1) multiplier.',
    'reporting_recent': 'Perturb only this many most recent context weeks; 0 = all.',
    'reporting_strength': 'Multiplier of drawn log reporting errors.',
    'reporting_missingness': 'Transfer donor reporting masks with the errors; false transports numerical errors only and retains native input availability.',
    'joint_weight': 'joint only: weight of the reconstruction loss relative to the forecast loss.',
    'signal_features': 'Optional causal 3/6/12-week level, slope and curvature features for targets and covariates, with optional three-week smoothing.',
    'coordinates': 'Census state internal-point latitude/longitude and non-US indicator.',
    'input_normalization': 'Fit per-location scales on training contexts only. Apply to all transformed inputs (b0), only counts (count), only shares (proportion), or neither (none).',
    'validation_calendar': 'season-relative blocks, or B0 blocks counted from the first stored week of each season.',
    'lookback': 'Context weeks per episode (the history the network sees).',
    'count_transform': 'Admissions in model space: raw counts, rate per 100,000, or its sqrt / fourth root / log1p '
                       '(`model/network.py` `transform_counts`).',
    'ed_transform': 'ED proportions in model space (`model/network.py`); scores stay in native units.',
    'geography': 'Adds log population and a native-US flag per location as features.',
    'season_context': 'Where the season stands from the admissions input window: own drop from the window maximum and weeks since it, and the national and 8-nearest-state means of those and of the share apparently past their peak (8 features; 2026-12-07).',
    'continuations': 'Add a six-week summary, optionally with mean and spread of matched four-week changes from other seasons.',
    'season_code': 'Number of learned coordinates summarizing cross-state trajectory histories at each issuance.',
    'season_bag': 'Fraction of training mass redistributed across seasons by a fixed exponential draw per season and seed, within each target.',
    'far_share': 'Fraction of the first four forecast weeks’ training mass assigned to weeks three and four. Zero keeps the original weighting.',
    'season_draw': 'Also infer the scale of each shared random coordinate from those histories.',
    'season_trace': 'Update a shared GRU from weekly cross-state summaries or feed it the same summaries averaged over time.',
    'local_weeks': 'Only expose the most recent weeks to the neural network. Zero uses the full input window. Reporting corrections are unchanged.',
    'long_season': 'Let the pooled season representation alone see the full window when local_weeks restricts local histories.',
    'turn_width': 'Positive values fit a smooth switch between two sampled growth rates. Width is measured in weeks.',
    'path_basis': 'Interpret the same sampled output coordinates as log levels, weekly increments, or weekly changes in growth.',
    'turn_weight': 'Training weight for whether the second fortnight exceeds the first and by how much.',
    'change_weight': 'Training weight for fair CRPS of signed changes between all pairs of the first four forecast weeks.',
    'long_change_weight': 'Training weight for fair CRPS of changes four and eight weeks apart on twelve-week paths.',
    'movement_weight': 'Training weight for fair CRPS of the signed change in mean level from the first two to the next two forecast weeks on an asinh scale.',
    'rise_weight': 'After a reported rise, score decline and continued growth at the earlier pace in sampled four-week paths.',
    'collective_share': 'Share of the rise loss on fractions of rising states that decline or continue together.',
    'weekly_noise': 'Learn the scale of weekly deviations around each sampled growth path on log count and logit share scales.',
    'weekly_rho': 'Lag-one correlation of the standardized weekly deviations.',
    'learn_rho': 'Predict weekly correlation from local context, bounded between zero and 0.95.',
    'curvature_share': 'Fraction of the change loss allocated to scores of consecutive second differences.',
    'weekly_selection': 'Select epochs from the weekly validation loss alone when training also scores paths or peaks.',
    'tail_share': 'For extended trajectories reserve this fraction of the weekly forecast loss for weeks 5 onward. Zero keeps ordinary horizon weighting.',
    'dynamics': 'Recent-dynamics feature block (30 slope/acceleration/age/validity features); see architecture.md.',
    'loss_weights': 'Training target weights: the problem objective, count targets only, or proportion targets only.',
    'encoder': 'Temporal context encoder; see architecture.md.',
    'spatial': 'Cross-location exchange, including attention restricted to own-state or HHS-region locations, or unrestricted attention; '
               'see architecture.md.',
    'heads': 'State and US output heads shared or separate (`state_us`).',
    'sum_wis_weight': 'Auxiliary four-week flu admission sum WIS weight; sampled heads only; normalized by four times training-only admission Q95.',
    'decoder': 'Horizon decoder: existing modulated residual (`legacy`), `residual2`, direct ordered quantiles, or `growth`: sampled '
               'paths of log(count + 0.5) / logit share built from a level, a growth rate and weekly changes in growth (2026-12-07).',
    'signal_dropout': 'Training-only: probability that an episode has one whole input signal (an input history or a covariate, '
                      'all weeks and locations, chosen uniformly) hidden from the network, so forecasts must also come from '
                      'the other signals (2026-12-07).',
    'decoder_blocks': 'Residual decoder depth (0 = original head).',
    'noise': 'Global latent noise, or global plus a per-location latent (`local`).',
    'us_error': 'Extra common noise factor (`shared_factor`); see architecture.md.',
    'latent': 'Global latent (noise) dimension.',
    'width': 'Hidden width of the network.',
    'epochs': 'Epoch cap (the fixed number of epochs when patience = 0).',
    'patience': 'Early-stopping patience in epochs; 0 = fixed epochs, no validation weeks; > 0 selects the epoch '
                'on the validation weeks, then refits on the full training seasons (design §4).',
    'batch_size': 'Episodes per optimizer step.',
    'members': 'Sampled members per training episode (fair CRPS loss).',
    'lr': 'Adam learning rate.',
    'head_sharing': 'Output sharing: shared, three pathogen heads, or six target heads; see architecture.md.',
    'adapter_width': 'Hidden units in a residual update between the joint encoder and the horizon decoder.',
    'pathogen_adapter': 'Give each pathogen its own update shared by its admissions and ED targets.',
    'pathogen_inputs': 'For each neural prediction hide other pathogens at training and evaluation. Leave upstream reporting corrections unchanged.',
    'annual_calendar': 'Annual sine/cosine and Christmas-timing features.',
    'holiday_calendar': 'With annual_calendar: replace the three calendar features by holiday-window features only (Christmas/New Year '
                        'and Thanksgiving within the newest reported weeks or the four target weeks; zero elsewhere), so the network can '
                        'learn holiday effects without the annual phase that encodes a typical season timing (2026-12-08).',
    'holiday_append': 'With annual_calendar: keep the three calendar features and append the holiday-window features (2026-12-08).',
    'holiday_gain': 'Growth decoder: scale zero-initialized, learned offsets for the Christmas and following target weeks.',
    'holiday_relative': 'Subtract the offset for the last available week of each input series from its forecast offsets.',
    'fixed_holidays': 'Build appended holiday windows from the real date before randomizing seasonal timing during training.',
    'calendar_jitter': 'Training only: shift each example\'s calendar date by a uniform random offset within +/- this many days, so '
                       'the network cannot tie the turn to a fixed date; off at validation and scoring (2026-12-08).',
    'location_embedding': 'Dimension of a learned location-ID embedding (0 = none).',
    'fit_partition': 'One model for all targets, or separately fitted models per problem group / target; see architecture.md.',
    'validation_members': 'Members drawn for the early-stopping validation loss.',
    'weight_decay': 'Adam weight decay.',
    'covariate_encoder': 'Raw standardized history, signed-log trailing-three-week smoothing, six summaries, a shared 4-dimensional encoder, or recent growth (level, 1/2-week log growth, acceleration) plus coverage/age.',
    'covariate_set': "`+`-joined named covariate sets declared by the dataset; `none` = none; see "
                     'workflow.md and experiments/b-2-t0/index.md#protocol.',
    'corrector_covariate_set': 'Named subset of the network covariates available to correction trees; blank uses all.',
    'future_signal_weight': 'Training weight of a separate shared-context forecast of future observed signals.',
    'future_signal_inputs': 'all or subset; only the auxiliary training pass can hide whole input signals.',
    'future_signal_covariates': 'Named covariates with observed future labels in the auxiliary head.',
    'validation_weeks': 'patience > 0 only: consecutive early-stopping weeks hidden per block (design §4).',
    'validation_spacing': 'patience > 0 only: one validation block every this many weeks of a training season.',
    'autoencoder_weight': 'Weight of the input-reconstruction loss: a head rebuilds every input history (all lookback weeks, '
                          'normalized model space, mean squared error over observed cells) from the location code (2026-10-24).',
    'autoencoder_mask': 'Probability that each training input cell is hidden from the encoder (masked autoencoding); '
                        'the reconstruction target keeps it. Also used in autoencoder pretraining.',
    'masked_signal_weight': 'Training loss weight for predicting one whole input signal hidden from the common context. '
                            'Targets are observed cells of the training input histories, including covariates.',
    'bottleneck': 'Size of a linear code the per-location, per-target representation passes through before the decoder (0 = none).',
    'autoencoder_pretrain_steps': 'Pretraining updates on the extra-series corpus before normal training (0 = off).',
    'autoencoder_corpus': 'Extra series for pretraining, rescaled per location to the fit-only flu Q95: pre-2022 state ILI (ili), '
                          'COVID and RSV admissions/ED of the panel on fitting weeks (pathogens), or both.',
    'autoencoder_pretrain_task': 'Pretraining objective on the corpus: masked input reconstruction, forecasting its future, or both.',
    'latent_model': 'Episode latent: fixed standard normal (fixed) or conditional VAE (cvae), a prior learned from the history '
                    'plus, in training, a posterior that sees the future labels.',
    'cvae_weight': 'cvae: weight of the fair CRPS of posterior-latent samples (future reconstruction).',
    'kl_weight': 'cvae: weight of KL(posterior || prior), nats per episode.',
    'amplitude_sd': 'Training-only amplitude augmentation: each episode\'s admission and ED-share inputs and labels are multiplied by '
                    'one factor exp(N(0, amplitude_sd)) (proportions capped at 1), so the network sees larger and smaller '
                    'epidemics than the training seasons (2026-11-21, flu search: every model is far too low near peaks).',
    'wave_scale': 'Multiply training admission or ED histories by 1, 1/2 or 1/4 (symmetric variants use 2, 1 or 1/2). Restore draws to original units before scoring.',
    'newest_mask': 'Training-only: probability that each location\'s newest input week (every input history) is hidden from '
                   'the network, as when a state\'s report is missing at the deadline (2026-11-22, flu search).',
    'validation_offset': 'patience > 0 only: week of each training season where the first block starts '
                         "(0-based, counted from the season's first epiweek, CDC week 31).",
}


def _encode(name, value):
    if name in CODES:
        if value not in CODES[name]:
            raise ValueError(f'Invalid {name}: {value!r}')
        return str(value)
    if isinstance(value, bool):
        return '1' if value else '0'
    if isinstance(value, float):
        return repr(value)  # round-trips exactly, unlike `:g` (which loses precision past 6 sig figs)
    return str(value)


def _decode(name, raw, field_type):
    if name in CODES:
        if raw not in CODES[name]:
            raise ValueError(f'Invalid {name}: {raw!r}')
        return raw
    if field_type is bool:
        if raw not in ('0', '1'):
            raise ValueError(f'Invalid {name}: {raw!r}')
        return raw == '1'
    try:
        return field_type(raw)
    except (TypeError, ValueError) as error:
        raise ValueError(f'Invalid {name}: {raw!r}') from error


@dataclass(frozen=True)
class Scenario:
    # Training histories and their reporting errors / corrections.
    history_source: str = 'finalized'
    history_correction: bool = False
    reconstruction_labels: bool = False
    error_scope: str = 'all'
    error_signals: str = 'admissions'
    corrector_examples: str = 'synthetic'
    network_coverage: int = 1
    corrector_model: str = 'tree'
    input_set: str = 'all'
    ili_units: str = 'own'
    ili_steps: int = 200
    ed_pretrain_steps: int = 0
    state_pretrain_steps: int = 0
    correction_weeks: int = 8
    correction_ed: bool = False
    ili_training: str = 'none'
    ili_series: str = 'values'
    ili_path: str = 'data/processed/historical_ili.npz'
    ili_weight: float = .25
    growth_anchor: bool = False
    reporting_probability: float = 1.
    reporting_min_windows: int = 8
    reporting_random_strength: bool = False
    reporting_recent: int = 0
    joint_weight: float = 1.
    correction_penalty: float = 10.
    correction_strength: float = 1.
    reporting_missingness: bool = True
    reporting_method: str = 'local_log'
    reporting_strength: float = 1.
    reconstruction_weeks: int = 2
    # Network shape and training budget.
    lookback: int = 12
    count_transform: str = 'fourth_root'
    ed_transform: str = 'linear'
    geography: bool = True
    coordinates: bool = False
    dynamics: bool = True
    season_context: bool = False
    season_code: int = 0
    continuations: str = 'none'
    season_bag: float = 0.
    far_share: float = 0.
    season_draw: bool = False
    season_trace: str = 'none'
    local_weeks: int = 0
    long_season: bool = False
    turn_width: float = 0.
    path_basis: str = 'acceleration'
    turn_weight: float = 0.
    change_weight: float = 0.
    long_change_weight: float = 0.
    movement_weight: float = 0.
    rise_weight: float = 0.
    collective_share: float = 0.
    weekly_noise: bool = False
    weekly_rho: float = 0.
    learn_rho: bool = False
    curvature_share: float = 0.
    weekly_selection: bool = False
    tail_share: float = 0.
    loss_weights: str = 'objective'
    encoder: str = 'mlp'
    spatial: str = 'none'
    heads: str = 'shared'
    decoder: str = 'legacy'
    shared_wave: str = 'none'
    save_samples: bool = False
    decoder_blocks: int = 0
    sum_wis_weight: float = 0.
    noise: str = 'global'
    us_error: str = 'none'
    latent: int = 16
    width: int = 64
    epochs: int = 50
    patience: int = 0
    batch_size: int = 8
    members: int = 128
    lr: float = .001
    head_sharing: str = 'shared'
    adapter_width: int = 0
    pathogen_adapter: bool = False
    pathogen_inputs: bool = False
    annual_calendar: bool = True
    holiday_calendar: bool = False
    holiday_append: bool = False
    holiday_gain: float = 0.
    holiday_relative: bool = False
    fixed_holidays: bool = False
    calendar_jitter: int = 0
    location_embedding: int = 0
    fit_partition: str = 'all'
    validation_members: int = 256
    weight_decay: float = 0.
    # Covariates and evaluation.
    covariate_encoder: str = 'raw'
    signal_features: str = 'none'
    covariate_set: str = 'none'
    corrector_covariate_set: str = ''
    input_normalization: str = 'none'
    training_target_lag: int = 0
    validation_calendar: str = 'season'
    # Cross-validation early stopping (user decision 2026-09-22: CV settings belong to
    # the scenario). Only used when patience > 0: hide `validation_weeks` consecutive
    # weeks of every `validation_spacing`, from week `validation_offset` of each
    # training season (defaults: 0-based weeks 4-6, 20-22, 36-38 counted from the
    # season's first epiweek, CDC week 31). See dataset/cv.py.
    validation_weeks: int = 3
    validation_spacing: int = 16
    validation_offset: int = 4
    # B5 / B4.polish options (2026-10-06); defaults reproduce B4 exactly.
    error_seasons: str = 'latest'
    actual_share: float = 0.
    correction_realizations: int = 1
    uncorrected_share: float = 0.
    correction_noise: float = 0.
    correction_noise_train: bool = False
    log_loss_weight: float = 0.
    extra_log_weight: float = 0.
    excess_weeks: int = 0
    path_loss_weight: float = 0.
    peak_loss_weight: float = 0.
    first_peak_share: float = 0.
    peak_log_loss_weight: float = 0.
    covariate_dropout: float = 0.
    training_window: str = 'all'
    stress_views: bool = False
    # A prescribed empirical reporting process, shared by every held-out season.
    error_reference: str = ''
    forecast_view: str = 'corrected'
    # Autoencoder and conditional-VAE options (2026-10-24); defaults reproduce earlier recipes.
    autoencoder_weight: float = 0.
    autoencoder_mask: float = 0.
    bottleneck: int = 0
    autoencoder_pretrain_steps: int = 0
    autoencoder_corpus: str = 'ili_pathogens'
    autoencoder_pretrain_task: str = 'reconstruct'
    latent_model: str = 'fixed'
    cvae_weight: float = 1.
    kl_weight: float = .01
    # Amplitude augmentation (2026-11-21): SD of the log factor rescaling each training episode's counts/proportions.
    amplitude_sd: float = 0.
    wave_scale: str = 'none'
    # Newest-week masking (2026-11-22): probability each location's newest input week is hidden during training.
    newest_mask: float = 0.
    release_dropout: float = 0.
    release_unit: str = 'all'
    long_outages: bool = False
    uniform_outages: bool = False
    ed_delay: float = 0.
    empty_anchor: str = 'default'
    masked_signal_weight: float = 0.
    future_signal_weight: float = 0.
    future_signal_inputs: str = 'all'
    future_signal_covariates: str = 'none'
    signal_dropout: float = 0.

    def __post_init__(self):
        if not 0 <= self.season_bag <= 1 or not 0 <= self.far_share < 1:
            raise ValueError('Use season_bag in [0, 1] and far_share in [0, 1)')
        if (self.season_bag or self.far_share) and (self.tail_share or self.sum_wis_weight):
            raise ValueError('Season and horizon weighting require the weekly objective without tail or total loss')
        if self.extra_log_weight < 0 or not 0 <= self.excess_weeks <= self.lookback or (self.excess_weeks and not self.extra_log_weight):
            raise ValueError('Use nonnegative extra_log_weight and a window within lookback only when this weight is positive')
        if not 0 <= self.tail_share < 1:
            raise ValueError('tail_share must be in [0, 1)')
        if self.turn_width < 0 or (self.turn_width and self.decoder != 'growth'):
            raise ValueError('turn_width must be nonnegative and requires the growth decoder')
        if (min(self.change_weight,self.long_change_weight)<0 or
                ((self.change_weight or self.long_change_weight or self.weekly_noise) and self.decoder != 'growth')):
            raise ValueError('Weekly deviations and nonnegative change weights require sampled growth paths')
        if self.movement_weight < 0 or (self.movement_weight and self.decoder != 'growth'):
            raise ValueError('Movement weight must be nonnegative and requires sampled growth paths')
        if self.rise_weight < 0 or (self.rise_weight and (self.decoder!='growth' or self.input_set!='target'
                                                        or self.lookback<5 or self.wave_scale!='none')):
            raise ValueError('Rise scoring requires sampled growth and at least five weeks of target inputs')
        if not 0 <= self.collective_share <= 1 or (self.collective_share and not self.rise_weight):
            raise ValueError('A collective fraction requires positive rise weight')
        if not 0 <= self.curvature_share <= 1 or (self.curvature_share and not self.change_weight):
            raise ValueError('Curvature requires a fraction of a positive change weight')
        if (not 0 <= self.weekly_rho < 1 or (self.learn_rho and self.weekly_rho)
                or ((self.weekly_rho or self.learn_rho) and not self.weekly_noise)):
            raise ValueError('Choose fixed or learned correlation with weekly deviations enabled')
        if self.path_basis != 'acceleration' and (self.decoder != 'growth' or self.turn_width):
            raise ValueError('Alternative path bases require the growth decoder without a transition')
        if self.turn_weight < 0 or (self.turn_weight and (self.decoder not in ('legacy', 'residual2', 'growth')
                                                        or self.encoder.startswith('series_'))):
            raise ValueError('turn_weight requires sampled paths')
        if self.continuations != 'none' and (self.lookback < 6 or self.fit_partition != 'pathogen'
                or self.input_set != 'target' or self.encoder not in ('mlp','gru') or not self.annual_calendar
                or self.history_source!='artificial' or self.history_correction or self.ili_training!='none'
                or self.autoencoder_pretrain_steps or self.ed_pretrain_steps or self.state_pretrain_steps
                or self.masked_signal_weight or self.future_signal_weight or self.latent_model!='fixed'):
            raise ValueError('Continuation features require independent panel fits with target histories and an annual calendar')
        if self.season_code < 0 or (self.season_code and self.encoder.startswith('series_')):
            raise ValueError('season_code needs a nonnegative size and panel encoder')
        if self.season_trace != 'none' and not self.season_code:
            raise ValueError('The recurrent season summary requires a positive season_code')
        if self.local_weeks and (not 0 < self.local_weeks < self.lookback or self.encoder != 'mlp'
                                 or self.covariate_set != 'none' or self.signal_features != 'none'
                                 or self.season_context or self.coordinates):
            raise ValueError('Local truncation needs a shorter window and a plain MLP with no auxiliary histories')
        if self.long_season and (not self.local_weeks or not self.season_code or self.season_trace != 'none'):
            raise ValueError('long_season requires local truncation and a pooled season code')
        if self.adapter_width < 0 or (self.pathogen_adapter and not self.adapter_width):
            raise ValueError('Use a positive adapter width for pathogen adapters')
        if self.adapter_width and (self.fit_partition != 'all' or self.encoder.startswith('series_')):
            raise ValueError('Adapters require jointly fitted panel encoders')
        if self.pathogen_inputs:
            if (self.encoder.startswith('series_') or self.covariate_set != 'none' or self.autoencoder_weight
                    or self.autoencoder_pretrain_steps or self.masked_signal_weight or self.future_signal_weight
                    or self.latent_model != 'fixed'):
                raise ValueError('Pathogen input masking needs a panel model without auxiliary signals or posterior labels')
            if self.fit_partition == 'all' and (self.decoder != 'quantile' or self.calendar_jitter):
                raise ValueError('Joint pathogen masking requires direct quantiles without random date shifts')
        if self.season_draw and (not 0 < self.season_code <= self.latent or self.decoder.startswith('quantile')
                                 or self.latent_model != 'fixed'):
            raise ValueError('season_draw needs a sampled decoder and season_code between 1 and latent')
        for key in CODES:
            if getattr(self, key) not in CODES[key]:
                raise ValueError(f'Invalid {key}: {getattr(self, key)!r}')
        if self.shared_wave != 'none' and (self.decoder not in ('legacy', 'residual2') or
                self.encoder != 'mlp' or self.heads != 'shared' or self.head_sharing != 'shared' or
                self.fit_partition == 'target' or self.us_error != 'none' or self.growth_anchor or
                self.reconstruction_labels or self.latent_model != 'fixed' or self.ili_training != 'none' or
                self.autoencoder_weight or self.autoencoder_pretrain_steps):
            raise ValueError('Shared waves require a paired sampled MLP, shared heads, and no reconstruction/transfer or extra output noise')
        if self.error_reference and self.error_reference not in ('2023-2024','2024-2025','2025-2026'):
            raise ValueError('error_reference must name a completed reporting season')
        if self.corrector_examples == 'synthetic_then_real' and self.corrector_model != 'mlp':
            raise ValueError('Synthetic pretraining then real examples needs corrector_model=mlp')
        if self.decoder_blocks not in (0, 2, 3, 4):
            raise ValueError('decoder_blocks must be 0 (original head), 2, 3 or 4')
        if self.decoder_blocks and (self.encoder != 'mlp' or self.decoder not in ('legacy', 'residual2', 'quantile', 'growth')):
            raise ValueError('Residual decoder depth requires an MLP sampled or ordered-quantile head')
        if (self.path_loss_weight or self.peak_loss_weight or self.peak_log_loss_weight) and (self.decoder not in ('legacy', 'residual2', 'growth')
                                                                 or self.encoder in ('series_mlp', 'series_mixer')):
            raise ValueError('Path and peak losses need a sampled MLP-family model (joint draws)')
        if min(self.path_loss_weight, self.peak_loss_weight, self.peak_log_loss_weight) < 0:
            raise ValueError('Path and peak loss weights must be nonnegative')
        if not 0 <= self.first_peak_share <= 1 or (self.first_peak_share and not self.peak_loss_weight):
            raise ValueError('first_peak_share needs positive peak loss and a share between zero and one')
        if self.weekly_selection and not (self.path_loss_weight or self.peak_loss_weight or self.peak_log_loss_weight):
            raise ValueError('Weekly selection is already used without a path or peak loss')
        if not 0 <= self.sum_wis_weight <= 1:
            raise ValueError('Sum WIS weight must be between zero and one')
        if self.sum_wis_weight and (self.decoder not in ('legacy', 'residual2', 'growth') or self.encoder in ('series_mlp', 'series_mixer')):
            raise ValueError('Sum WIS requires a sampled model')
        if self.ili_series != 'values' and (self.ili_training != 'pretrain' or self.encoder != 'mlp'):
            raise ValueError('Historical lab curves require MLP pretraining')
        if self.ili_units != 'own' and self.ili_training == 'none':
            raise ValueError('Scaled ILI requires ILI training')
        if self.ed_pretrain_steps < 0 or (self.ed_pretrain_steps and (self.encoder != 'mlp' or self.ili_training != 'none')):
            raise ValueError('ED pretraining needs an MLP encoder and no ILI transfer')
        if self.ili_steps < 1 or self.correction_weeks < 1:
            raise ValueError('Invalid ILI or correction budget')
        if self.growth_anchor and self.encoder not in ('series_mlp', 'series_mixer', 'mlp'):
            raise ValueError('Growth anchor needs an MLP or shared series encoder')
        if not (0 <= self.actual_share <= 1 and 0 <= self.uncorrected_share <= 1 and 0 <= self.covariate_dropout <= 1
                and self.correction_realizations >= 1 and self.correction_noise >= 0 and self.log_loss_weight >= 0
                and self.network_coverage in (0, 1)):
            raise ValueError('Invalid B5 vintage/nowcast/loss option')
        if self.history_correction and self.history_source != 'artificial':
            raise ValueError('history_correction corrects artificial training histories (history_source=artificial)')
        if self.reconstruction_labels and (self.history_source != 'artificial' or self.history_correction):
            raise ValueError('reconstruction_labels is implemented with uncorrected artificial histories only')
        if (self.correction_realizations > 1 or self.uncorrected_share or self.correction_noise_train) and not self.history_correction:
            raise ValueError('Correction realizations, uncorrected share and training noise need corrected training histories')
        if self.correction_noise_train and not self.correction_noise:
            raise ValueError('Training correction noise needs correction_noise > 0')
        if (self.actual_share or self.error_seasons != 'latest') and self.history_source != 'artificial':
            raise ValueError('Actual-report mixing and multi-season vintages need artificial training reports')
        if self.ili_weight < 0:
            raise ValueError('Historical source loss weight must be nonnegative')
        if self.decoder in ('quantile', 'quantile_small') and (self.noise != 'global' or self.us_error != 'none'):
            raise ValueError('Direct quantiles cannot add sampled output noise')
        if self.ili_series.endswith('_pair'):
            if (self.ili_units != 'own' or self.decoder != 'growth' or self.input_set!='target'
                    or self.covariate_set!='none' or self.continuations!='none' or self.state_pretrain_steps):
                raise ValueError('Source-specific pretraining needs a growth MLP using paired target histories')
        elif self.ili_training != 'none' and self.encoder not in ('series_mlp', 'series_mixer') and \
                (self.encoder != 'mlp' or self.ili_training != 'pretrain' or self.ili_units != 'flu_scaled'):
            raise ValueError('Historical ILI needs a shared series encoder, or flu-scaled panel pretraining of a flu MLP')
        if self.encoder in ('series_mlp', 'series_mixer') and (self.fit_partition != 'all' or self.spatial != 'none'):
            raise ValueError('Series models use one shared fit, no spatial messages or covariates')
        if not 0 <= self.reporting_probability <= 1 or self.reporting_recent < 0 or self.joint_weight <= 0:
            raise ValueError('Invalid revision probability, recent window, or joint loss weight')
        if self.reporting_min_windows < 2:
            raise ValueError('At least two reporting windows are required for distinct-origin draws')
        if self.correction_penalty <= 0 or not 0 <= self.correction_strength <= 1:
            raise ValueError('Invalid nowcaster settings')
        if not 0 < self.reporting_strength <= 2:
            raise ValueError('reporting_strength must be in (0, 2]')
        if self.validation_calendar == 'b0' and not self.patience:
            raise ValueError('B0 validation calendar requires early stopping')
        if min(self.lookback, self.latent, self.width, self.epochs, self.batch_size) < 1 or self.members < 2:
            raise ValueError('Positive dimensions/epochs required; training members >= 2')
        if self.lookback < 2:
            raise ValueError('lookback must be at least two weeks')
        if not 0 <= self.training_target_lag < self.lookback:
            raise ValueError('training_target_lag must be nonnegative and shorter than lookback')
        if self.validation_members < 2 or self.location_embedding < 0 or self.weight_decay < 0:
            raise ValueError('Validation members >=2, nonnegative embedding and weight decay required')
        if self.patience < 0 or (self.patience and self.patience >= self.epochs):
            raise ValueError('Patience must be 0 (fixed epochs) or below the epoch cap')
        if not (0 < self.lr < float('inf')):
            raise ValueError(f'lr must be finite and positive: {self.lr}')
        if self.spatial not in ('none', 'pooled', 'national_broadcast', 'gated_pool') and self.width % 4:
            raise ValueError('Spatial attention requires width divisible by four')
        if self.reconstruction_weeks < 1 or self.reconstruction_weeks > self.lookback:
            raise ValueError('reconstruction_weeks must be between 1 and lookback')
        if not (1 <= self.validation_weeks and 0 <= self.validation_offset
                and self.validation_offset + self.validation_weeks <= self.validation_spacing):
            raise ValueError('Need 1 <= validation_weeks and 0 <= validation_offset, '
                             'validation_offset + validation_weeks <= validation_spacing')
        if not self.patience and (self.validation_weeks, self.validation_spacing, self.validation_offset) != (3, 16, 4):
            raise ValueError('validation_* settings only apply with patience > 0')
        if min(self.autoencoder_weight, self.autoencoder_mask, self.bottleneck, self.autoencoder_pretrain_steps,
               self.cvae_weight, self.kl_weight) < 0 or self.autoencoder_mask >= 1:
            raise ValueError('Invalid autoencoder or conditional-VAE option')
        if self.autoencoder_pretrain_steps and (self.encoder != 'mlp' or self.ili_training != 'none'
                                                or self.ed_pretrain_steps or self.state_pretrain_steps):
            raise ValueError('Autoencoder pretraining needs an MLP encoder and no other pretraining')
        if not 0 <= self.masked_signal_weight < float('inf'):
            raise ValueError('Masked signal loss weight must be finite and nonnegative')
        if self.masked_signal_weight and (self.encoder in ('series_mlp', 'series_mixer') or self.input_normalization != 'b0'):
            raise ValueError('Masked signal prediction requires a common context and training-only input scales')
        if not 0 <= self.future_signal_weight < float('inf') or self.future_signal_inputs not in ('all', 'subset'):
            raise ValueError('Invalid future signal weight or input view')
        if self.future_signal_weight and (self.encoder != 'mlp' or self.input_normalization != 'b0'
                or self.history_source == 'reported' or self.fit_partition == 'target'
                or self.masked_signal_weight or self.covariate_encoder != 'summary'):
            raise ValueError('Future signals require the shared MLP, fit-only scales and scheduled-final histories')
        if not self.future_signal_weight and (self.future_signal_inputs != 'all' or self.future_signal_covariates != 'none'):
            raise ValueError('A future signal input view or covariate label needs a positive loss weight')
        if self.latent_model == 'cvae' and (self.decoder not in ('legacy', 'residual2') or self.encoder != 'mlp'):
            raise ValueError('A conditional-VAE latent needs a sampled MLP model')
        if self.fixed_holidays and (not self.annual_calendar or not self.holiday_append or self.holiday_calendar or self.calendar_jitter <= 0):
            raise ValueError('fixed_holidays needs annual_calendar, holiday_append and positive calendar_jitter')
        if self.holiday_gain < 0 or (self.holiday_gain and (self.decoder!='growth' or not self.annual_calendar)):
            raise ValueError('Holiday offsets require nonnegative gain, annual calendar and growth paths')
        if self.holiday_relative and not self.holiday_gain:
            raise ValueError('Relative holiday offsets need positive gain')
        if not 0 <= self.signal_dropout < 1:
            raise ValueError('signal_dropout must be in [0, 1)')
        if self.decoder == 'growth' and (self.encoder in ('series_mlp', 'series_mixer') or self.heads != 'shared'
                or self.head_sharing != 'shared' or self.us_error != 'none' or self.growth_anchor):
            raise ValueError('Growth paths need one shared head, no national factor and no growth anchor')
        if not 0 <= self.newest_mask < 1:
            raise ValueError('newest_mask must be in [0, 1)')
        if not 0 <= self.release_dropout < 1 or (not self.release_dropout and self.release_unit != 'all'):
            raise ValueError('Use release_dropout in [0, 1) and select a unit only with positive dropout')
        if self.long_outages and (not self.release_dropout or self.lookback < 7):
            raise ValueError('Long outages require release dropout and at least seven weeks')
        if self.uniform_outages and (not self.release_dropout or self.long_outages):
            raise ValueError('Uniform outages require release dropout and replace long_outages')
        if not 0 <= self.ed_delay < 1 or (self.ed_delay and self.release_unit != 'all'):
            raise ValueError('Use ed_delay in [0, 1) with common release gaps only')
        if self.empty_anchor != 'default' and (self.decoder not in ('quantile','growth') or self.encoder.startswith('series_')):
            raise ValueError('Alternative empty-history anchors require panel quantiles or growth')
        if not 0 <= self.amplitude_sd <= 1:
            raise ValueError('amplitude_sd must be in [0, 1]')
        if self.wave_scale!='none' and (self.amplitude_sd or self.decoder!='growth' or self.input_set!='target'
                                       or self.covariate_set!='none' or self.latent_model!='fixed'
                                       or self.extra_log_weight or self.autoencoder_weight):
            raise ValueError('Wave scaling requires sampled growth on target histories alone')
        if not self.input_set or not self.covariate_set:
            raise ValueError('input_set and covariate_set must be named by the dataset specification')

    @property
    def input_mode(self):
        """Episode inputs for fitting (`dataset.episodes`): actual Wednesday reports for
        `history_source=reported`, otherwise finalized targets on the documented T-0/T-1 schedule."""
        return 'reported' if self.history_source == 'reported' else 'scheduled_final'

    @property
    def scenario_string(self):
        return ','.join(f'{f.name}={_encode(f.name, v)}' for f in fields(self)
                        if (v := getattr(self, f.name)) != f.default)

    @classmethod
    def from_string(cls, value):
        """Any subset of `key=value` tokens, in any order; missing fields default."""
        if not value:
            return cls()
        field_types = {f.name: f.type for f in fields(cls)}
        options = {}
        for token in value.split(','):
            if '=' not in token:
                raise ValueError(f'Invalid scenario token: {token!r}')
            key, _, raw = token.partition('=')
            if key not in field_types:
                raise ValueError(f'Unknown scenario field: {key!r}')
            options[key] = _decode(key, raw, field_types[key])
        try:
            return cls(**options)
        except TypeError as error:
            raise ValueError(f'Invalid scenario string {value!r}: {error}') from error

    @property
    def run_id(self):
        """Filesystem-safe short name; the full string stays in manifests."""
        digest = hashlib.sha256(self.scenario_string.encode()).hexdigest()[:12]
        return f'{self.encoder}-{self.fit_partition}-{self.input_mode}-{digest}'

    def model_options(self):
        return dict(shared_wave=self.shared_wave, signal_features=self.signal_features, covariate_encoder=self.covariate_encoder, encoder=self.encoder, spatial=self.spatial, decoder=self.decoder, decoder_blocks=self.decoder_blocks, heads=self.heads,
                    noise=self.noise, head_sharing=self.head_sharing, count_transform=self.count_transform,
                    ed_transform=self.ed_transform, geography=self.geography, coordinates=self.coordinates, dynamics=self.dynamics,
                    season_context=self.season_context, annual_calendar=self.annual_calendar, holiday_calendar=self.holiday_calendar,
                    turn_width=self.turn_width, season_code=self.season_code, season_draw=self.season_draw,
                    **({'path_basis': self.path_basis} if self.path_basis != 'acceleration' else {}),
                    **({'weekly_noise': True} if self.weekly_noise else {}),
                    **({'weekly_rho': self.weekly_rho} if self.weekly_rho else {}),
                    **({'learn_rho': True} if self.learn_rho else {}),
                    **({'season_trace': self.season_trace} if self.season_trace != 'none' else {}),
                    **({'local_weeks': self.local_weeks, 'long_season': self.long_season} if self.local_weeks else {}),
                    **({'empty_anchor': self.empty_anchor} if self.empty_anchor != 'default' else {}),
                    adapter_width=self.adapter_width, pathogen_adapter=self.pathogen_adapter,
                    **({'pathogen_inputs': True} if self.pathogen_inputs else {}),
                    holiday_append=self.holiday_append, fixed_holidays=self.fixed_holidays, calendar_jitter=self.calendar_jitter,
                    **(dict(holiday_gain=self.holiday_gain,holiday_relative=self.holiday_relative) if self.holiday_gain else {}),
                    location_embedding=self.location_embedding,
                    us_error=self.us_error, growth_anchor=self.growth_anchor, bottleneck=self.bottleneck,
                    reconstruct_inputs=bool(self.autoencoder_weight or self.autoencoder_pretrain_steps),
                    latent_model=self.latent_model,
                    **({'predict_masked_signals': True} if self.masked_signal_weight else {}))
