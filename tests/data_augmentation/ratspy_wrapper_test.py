from raw_emg_aug_rats.data_augmentation.ratspy_wrapper import RatspyWrapper
from tests.data_augmentation.raw_signals_augumenter_test import RawSignalsAugumenterTest
import ratspy as rpy


class RawSignalsAugumenterDummyTest(RawSignalsAugumenterTest):

    __test__ = True

    def get_augumenters(self):
        return {
            "Default": RatspyWrapper(),
            "Custom": RatspyWrapper(
                aug_pipeline=rpy.AugmentationPipeline()
                + rpy.RandomTimeWarpAugmenter(
                    window_size=0, speed_ratio_range=(0.1, 0.5)
                )
            ),
        }

    def test_get_effective_pipeline(self):
        for aug_name, aug in self.get_augumenters().items():
            with self.subTest(aug_name=aug_name):
                effective_pipeline = aug._get_effective_pipeline()
                self.assertIsNotNone(
                    effective_pipeline, "Effective pipeline should not be None"
                )
                self.assertIsInstance(
                    effective_pipeline,
                    rpy.AugmentationPipeline,
                    "Effective pipeline should be an instance of AugmentationPipeline",
                )
