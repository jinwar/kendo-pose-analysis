"""Check phase alignment and support thresholds independently of video inference."""
import unittest
import numpy as np
from drill_templates import phase_times,average
from drill_manual_shinai import apply_manual

class DrillTests(unittest.TestCase):
    def test_piecewise_phase_uses_pts(self):
        t=np.array([0.,.1,.4,.8,1.7,2.9,3.])
        out=phase_times({'start_frame':1,'peak_frame':3,'end_frame':5},t)
        self.assertEqual(out[0],.1)
        self.assertEqual(out[-1],2.9)
        self.assertAlmostEqual(out[3],.38)
        self.assertAlmostEqual(out[12],2.06)
        self.assertTrue(np.all(np.diff(out)>0))

    def samples(self,angles):
        return [dict(direction='forward',phase_index=i,keypoints_normalized=[[0.,0.]]*17,
                     keypoint_scores=[.9]*17,shinai=dict(anchor_normalized=[1.,2.],angle_radians=a))
                for i in range(16) for a in angles]

    def test_directional_mean_wraps_at_pi(self):
        q=average(self.samples(np.deg2rad([179,-179,180,178,-178])),'test','forward')
        for f in q['frames']:
            self.assertAlmostEqual(abs(f['shinai']['angle_radians']),np.pi)
            self.assertEqual(f['shinai']['n'],5)

    def test_insufficient_or_conflicting_shafts_omitted(self):
        for angles in [[0,0],[0,0,np.pi,np.pi]]:
            q=average(self.samples(angles),'test','forward')
            self.assertTrue(all(f['shinai'] is None for f in q['frames']))

class ManualTests(unittest.TestCase):
    def setup_case(self):
        row=dict(strike=1,phase_index=2,source_frame=10,source_pose_xy=[[0.,2.]]*17,
                 anchor_xy=[0.,0.],standing_span_px=1000.,shinai={'excluded':True})
        data=dict(source_sha256={'A':'abc'},marks=[dict(name='A',strike=1,phase_index=2,
                  source_frame=10,segment_xy=[[1.,0.],[11.,0.]],method='manual_visual_direction')])
        return row,data

    def test_manual_direction_and_anchor_replace_rejected_detection(self):
        row,data=self.setup_case();apply_manual([row],'A','abc',data)
        self.assertEqual(row['shinai']['angle_radians'],0)
        self.assertEqual(row['shinai']['anchor_normalized'],[0.,0.])
        self.assertNotIn('excluded',row['shinai'])
        self.assertTrue(row['automatic_shinai']['excluded'])

    def test_wrong_source_or_frame_rejected(self):
        row,data=self.setup_case()
        with self.assertRaises(ValueError):apply_manual([row],'A','wrong',data)
        row['source_frame']=11
        with self.assertRaises(ValueError):apply_manual([row],'A','abc',data)

if __name__=='__main__':unittest.main()
