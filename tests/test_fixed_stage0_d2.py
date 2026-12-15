"""Validate C1 and D2 reference frames without a GPU."""
import hashlib
import json
import sys

import pytest
import torch

from benchmarks.cryoem.fixed_stage0 import FixedPhase1


def test_only_verified_d2_uses_the_asymmetric_unit(tmp_path, monkeypatch):
    monkeypatch.setattr(sys,"_fused_blind_guard",True,raising=False)
    def put(name,obj):
        (tmp_path/name).write_text(json.dumps(obj),encoding="utf8")
    (tmp_path/"original_600.pt").write_bytes(b"fixture")
    done=dict(step=600,guard_active=True,symmetry="C1",switched_after=0,
              sha256=hashlib.sha256(b"fixture").hexdigest())
    put("complete.json",done)
    put("config.json",dict(guard_active=True,radii=[8,12,16,20,22.87],
                           all_rows=10,E_mask_cosine_px=[32,42]))
    c1=FixedPhase1(tmp_path,24,128,1.072)
    assert c1.group is None and c1.info["directions"]=="fibonacci"
    done.update(symmetry="D2",switched_after=420)
    put("complete.json",done)
    group=torch.diag_embed(torch.tensor([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1.]]))
    evidence=dict(passed=False,selected_group="D2",map_group=group.tolist())
    put("verify420.json",evidence)
    with pytest.raises(ValueError,match="verification"):
        FixedPhase1(tmp_path,24,128,1.072)
    evidence["passed"]=True
    put("verify420.json",evidence)
    model=FixedPhase1(tmp_path,24,128,1.072)
    assert model.frames.shape==(24,3,3)
    torch.testing.assert_close(torch.linalg.det(model.frames),torch.ones(24))
    normals=model.frames[:,:,2]
    scores=torch.einsum("ik,gkl,jl->gij",normals,group,normals).amax(0)
    assert scores.fill_diagonal_(0).max()<.99999
    assert model.radii[-1]==pytest.approx(128*1.072/6)
