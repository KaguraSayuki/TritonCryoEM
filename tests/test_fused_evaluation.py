"""CPU mathematical and freeze-boundary checks; no experimental data access."""
import hashlib
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from benchmarks.cryoem.evaluate_empiar10335_fused import (
    fft_translation,fsc_crossing,map_pose_gauge,match_particle_names,
    pearson_cc,pose_errors,shell_fsc,transform_volume,verify_frozen_manifest)


def test_pearson_mask_removes_each_mean_and_is_offset_invariant():
    rng = np.random.default_rng(19)
    a,b = rng.normal(size=(12,12,12)),rng.normal(size=(12,12,12))
    mask = np.zeros_like(a)
    mask[2:10,3:9,1:11] = 1
    expected = np.corrcoef(a[mask>.5],b[mask>.5])[0,1]
    assert pearson_cc(a,b,mask) == pytest.approx(expected,abs=1e-14)
    assert pearson_cc(a+871,3*b-123,mask) == pytest.approx(expected,abs=2e-14)
    assert pearson_cc(a,a*2-791,mask) == pytest.approx(1.,abs=2e-14)
    assert pearson_cc(a,np.full_like(a,11),mask) is None


def test_fft_translation_and_volume_transform_use_same_sign():
    rng = np.random.default_rng(39)
    moving = np.zeros((20,20,20))
    moving[6:14,6:14,6:14] = rng.normal(size=(8,8,8))
    shift = np.array([2,-3,1])
    fixed = np.roll(moving,shift,axis=(0,1,2))
    np.testing.assert_array_equal(fft_translation(moving+55,fixed-103),shift)
    np.testing.assert_allclose(transform_volume(moving,np.eye(3),shift,order=1),fixed,atol=0)


@pytest.mark.parametrize("hand",[1,-1])
def test_pose_translation_and_handedness_gauge_preserve_projection_phases(hand):
    rng = np.random.default_rng(22)
    rotations = Rotation.random(7,random_state=rng).as_matrix()
    shifts = rng.normal(size=(7,2))
    orthogonal = Rotation.random(random_state=rng).as_matrix()@np.diag([hand,1,1])
    translation = np.array([2.2,-1.3,.8])
    reverse = np.eye(3)[::-1]
    fitted_r,fitted_s = map_pose_gauge(rotations,shifts,
        reverse@orthogonal@reverse,translation[::-1])
    np.testing.assert_allclose(np.linalg.det(fitted_r),1.,atol=1e-14)
    k = rng.normal(size=(7,3))
    k[:,2] = 0
    source = np.einsum("nij,nj->ni",rotations,k)
    target = np.einsum("nij,nj->ni",fitted_r,k)
    np.testing.assert_allclose(target,source@orthogonal.T,atol=1e-14)
    original_phase = -(k[:,:2]*shifts[:,::-1]).sum(1)
    mapped_phase = -(target*translation).sum(1)-(k[:,:2]*fitted_s[:,::-1]).sum(1)
    np.testing.assert_allclose(mapped_phase,original_phase,atol=2e-14)


def test_fsc_reports_first_downward_crossing_and_no_later_noise_peak():
    curve = np.array([0,1,.9,.8,.4,.7,.6,.1,.4])
    expected_shell = 3+(.8-.5)/(.8-.4)
    assert fsc_crossing(curve,.5,1.2) == pytest.approx(16*1.2/expected_shell)
    assert fsc_crossing(np.ones(9),.143,1.2) is None
    assert fsc_crossing(np.array([1,1,.1,.9,.8]),.5,1.2) is None
    rng = np.random.default_rng(781)
    a = rng.normal(size=(16,16,16))
    np.testing.assert_allclose(shell_fsc(a,a+130)[1:],1.,atol=3e-14)


def test_particle_identity_join_is_not_row_order_or_basename_guess():
    blind = ["000002@./particles/a.mrcs","000001@particles/b.mrcs"]
    oracle = ["1@particles/b.mrcs","2@particles/a.mrcs"]
    np.testing.assert_array_equal(match_particle_names(blind,oracle),[1,0])
    with pytest.raises(ValueError,match="unique"):
        match_particle_names(blind,[oracle[0],oracle[0]])
    with pytest.raises(ValueError,match="cover"):
        match_particle_names(blind,["1@elsewhere/b.mrcs",oracle[1]])


def test_d2_equivalent_oracle_rotations_have_zero_angular_error():
    r = Rotation.random(8,random_state=25).as_matrix()
    equivalent = np.diag([-1,1,-1])@r
    result = pose_errors(equivalent,np.zeros((8,2)),r,np.zeros((8,2)))
    assert result["angular_error_deg"]["rms"] < 3e-6
    assert result["shift_error_px"]["rms"] == 0


def _frozen_fixture(tmp_path):
    data,output,repo = tmp_path/"data",tmp_path/"data/blind/fused_wmma_v4",tmp_path/"repo"
    output.mkdir(parents=True)
    repo.mkdir()
    def entry(root,name,text):
        path = root/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(text)
        return dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),size_bytes=path.stat().st_size)
    names = ["phase3/c1/final.mrc","phase3/c1/half1.mrc","phase3/c1/half2.mrc","phase3/c1/assignments.npz"]
    files = {name:entry(output,name,"frozen synthetic artifact") for name in names}
    inputs = {"blind_no_poses_no_shifts.star":entry(data/"blind","blind_no_poses_no_shifts.star","identity-only")}
    sources = {"operator.py":entry(repo,"operator.py","pass\n")}
    manifest = dict(completed=True,files=files,inputs=inputs,sources=sources,
        particle_order=dict(input="blind_no_poses_no_shifts.star",identity_field="_rlnImageName",count=2),
        branches=[dict(name="c1",state="complete",final_map=names[0],half_maps=names[1:3],assignments=names[3])])
    path = output/"blind_manifest.json"
    path.write_text(json.dumps(manifest))
    return output,data,repo,manifest,hashlib.sha256(path.read_bytes()).hexdigest()


def test_frozen_manifest_rejects_modified_artifact_and_unfinished_state(tmp_path):
    output,data,repo,manifest,digest = _frozen_fixture(tmp_path)
    actual,verified = verify_frozen_manifest(output,data,repo,digest)
    assert verified == digest and actual["completed"]
    (output/"phase3/c1/final.mrc").write_text("tampered")
    with pytest.raises(ValueError,match="mismatch"):
        verify_frozen_manifest(output,data,repo,digest)
    manifest["completed"] = False
    path = output/"blind_manifest.json"
    path.write_text(json.dumps(manifest))
    new_digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match="not complete"):
        verify_frozen_manifest(output,data,repo,new_digest)


def test_frozen_manifest_rejects_digest_and_path_escape_before_artifact_read(tmp_path):
    output,data,repo,manifest,digest = _frozen_fixture(tmp_path)
    with pytest.raises(ValueError,match="SHA-256 mismatch"):
        verify_frozen_manifest(output,data,repo,"0"*64)
    manifest["files"]["../../protected.map"] = {"sha256":"0"*64}
    path = output/"blind_manifest.json"
    path.write_text(json.dumps(manifest))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match="escapes"):
        verify_frozen_manifest(output,data,repo,digest)
