from typing import Optional
from dexterous_bioprosthesis_2021_raw_datasets.data_augumentation.raw_signals_augumenter import (
    RawSignalsAugumenter,
)
from dexterous_bioprosthesis_2021_raw_datasets.data_augumentation.sampler_mixin import (
    SamplerMixin,
)
from dexterous_bioprosthesis_2021_raw_datasets.raw_signals.raw_signals import RawSignals
from dexterous_bioprosthesis_2021_raw_datasets.raw_signals.raw_signal import RawSignal
import numpy as np
from sklearn.exceptions import NotFittedError

import ratspy as rpy
from copy import copy, deepcopy


class RatspyWrapper(SamplerMixin, RawSignalsAugumenter ):

    def __init__(
        self,
        aug_pipeline: Optional[rpy.AugmentationPipeline] = None,
        parallel: bool = False,
    ) -> None:
        RawSignalsAugumenter.__init__(self)
        SamplerMixin.__init__(self)
        self.aug_pipeline = aug_pipeline
        self.parallel = parallel

    def _get_effective_pipeline(self):
        if self.aug_pipeline is None:
            pipeline = rpy.AugmentationPipeline() + rpy.Scaling(min=0.1, max=0.5)
            return pipeline
        return copy(self.aug_pipeline)
    
    def __deepcopy__(self, memo):
        new_instance = type(self)(
            aug_pipeline=None,
            parallel=self.parallel,
        )
        memo[id(self)] = new_instance
        if self.aug_pipeline is not None:
            new_instance.aug_pipeline = copy(self.aug_pipeline)
        return new_instance

    def fit(
        self,
        raw_signals: RawSignals,
    ) -> RawSignalsAugumenter:
        self._is_fitted = True
        self._effective_pipeline = self._get_effective_pipeline()
        return self

    def _check_if_fitted(self):
        if not hasattr(self, "_is_fitted") or not self._is_fitted:
            raise NotFittedError(
                "You must fit the augumenter before calling transform. Call fit() or fit_transform() first."
            )

    def _inner_transform(self, signal: RawSignal) -> RawSignal:
        t_signal = deepcopy(signal)
        raw_np_transformed = t_signal.to_numpy().T.astype(np.float64)
        fake_y = ["0"] * raw_np_transformed.shape[0]
        dataset = rpy.Dataset(raw_np_transformed, fake_y)
        self._effective_pipeline.augment_batch(dataset, parallel=False)

        desired_dtype = signal.signal.dtype
        t_signal.signal = dataset.features.T.astype(desired_dtype)

        return t_signal

    def transform(self, raw_signals: RawSignals) -> RawSignals:
        self._check_if_fitted()

        new_signals = raw_signals.initialize_empty()
        for sig in raw_signals:
            tsig = self._inner_transform(sig)
            new_signals.append(tsig)
        return new_signals

    def fit_transform(self, raw_signals: RawSignals) -> RawSignals:
        return self.fit(raw_signals).transform(raw_signals)
