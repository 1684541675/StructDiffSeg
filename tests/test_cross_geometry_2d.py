import copy
import unittest
from compare_cross_geometry_2d import validate_summaries, differences


def example(source,target):
    cross=source!=target
    return {
        "experiment_type":"frozen_checkpoint_cross_geometry_analysis" if cross else "frozen_checkpoint_geometry_analysis",
        "source_dataset":source,"target_dataset":target,"dataset":target,
        "checkpoint_sha256":source,"checkpoint_epoch":10,
        "evaluation_grid":[256,256],"metric_protocol":"metric",
        "sdf_radius_px":16,"boundary_band_px":3,
        "evaluation_seed":100042,"ddim_steps":3,"checkpoint_ddim_steps":3,
        "selection_split":"test","partial_test":False,"retrained":False,
        "source_test_split_sha256":source,"test_split_sha256":target,
        "evaluated_ids_sha256":target,"evaluated_ids":[target],
        "segmentation":{"cases_evaluated":1},
    }


class TestCrossGeometry(unittest.TestCase):
    def test_metadata(self):
        inputs=[example("bus","bus"),example("busi","busi"),
                example("bus","busi"),example("busi","bus")]
        validate_summaries(*inputs)
        for field,value in (("checkpoint_sha256","different"),("ddim_steps",20),
                            ("evaluated_ids",["other"]),("partial_test",True),
                            ("source_test_split_sha256","other")):
            bad=copy.deepcopy(inputs)
            bad[2][field]=value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_summaries(*bad)


if __name__=="__main__":
    unittest.main()
