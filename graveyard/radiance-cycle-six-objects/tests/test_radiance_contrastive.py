import unittest
import torch
from radiance_cycle.contrastive import FeatureKind,sample_target_indices,object_matching_loss

class ContrastiveTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_sampled_negatives_exclude_same_asset_and_duplicate_views(self):
        ids=['car','car','bench','apple','apple']
        index=sample_target_indices(ids,3,torch.Generator().manual_seed(7))
        self.assertEqual(tuple(index.shape),(5,3))
        for row,candidates in enumerate(index.tolist()):
            self.assertEqual(candidates[0],row)
            negative_ids=[ids[i] for i in candidates[1:]]
            self.assertNotIn(ids[row],negative_ids)
            self.assertEqual(len(set(negative_ids)),len(negative_ids))

    def test_own_targets_beat_an_average_prediction(self):
        target=torch.zeros(2,8,8,3);target[1]=1
        indices=torch.tensor([[0,1],[1,0]])
        perfect=object_matching_loss(target,target,indices,FeatureKind.IMAGE,0.1)
        average=object_matching_loss(target.mean(0,keepdim=True).expand_as(target),target,indices,FeatureKind.IMAGE,0.1)
        self.assertLess(float(perfect),float(average))

    def test_gradients_reach_all_feature_types(self):
        cases=[(FeatureKind.IMAGE,(3,8,8,3)),(FeatureKind.MULTIVIEW,(3,16,24,3)),(FeatureKind.FIELD,(3,8,8,8,4))]
        indices=sample_target_indices(['a','b','c'],1,torch.Generator().manual_seed(4))
        for kind,shape in cases:
            prediction=torch.rand(shape,requires_grad=True)
            loss=object_matching_loss(prediction,torch.rand(shape),indices,kind)
            loss.backward()
            self.assertTrue(torch.isfinite(prediction.grad).all())
            self.assertGreater(float(prediction.grad.abs().sum()),0)

    def test_single_object_has_zero_matching_loss(self):
        indices=sample_target_indices(['a','a'],3)
        target=torch.rand(2,8,8,3)
        loss=object_matching_loss(target,target,indices,FeatureKind.IMAGE)
        self.assertEqual(float(loss),0)
