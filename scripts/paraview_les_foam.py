"""
Mac ParaView 6.1.1 バッチレンダリング — OpenFOAM ケースを直接読んで Q 等値面アニメーション
==========================================================================================
scripts/paraview_mac.py（VTK 経由）と同じ見た目（Q=2000 等値面を p で色付け、同じカメラ）で、
foamToVTK を使わずにケースを直接読み、Q 値を ParaView 内で計算する。VTK を作らないのでディスクをほぼ使わない。

使い方（macOS ホスト）:
  uv run python scripts/paraview_les_foam.py cases/runs/naca0012_les_a14 [--out docs/figures/les_paraview_t1] [--tmin 0 --tmax 1.0]
  （内部で pvpython を呼ぶ。直接: /Applications/ParaView-6.1.1.app/Contents/bin/pvpython scripts/paraview_les_foam.py ...）

出力:
  <out>/frame_XXXX.png（全時刻）と <out>/<ケース名>_Q2000.mp4（25 fps）
"""
import argparse
import os
import subprocess
import sys
import time

PV_PYTHON = "/Applications/ParaView-6.1.1.app/Contents/bin/pvpython"
Q_ISO_VALUE = 2000.0
P_MIN, P_MAX = -1500.0, 400.0           # paraview_mac.py と同じ色範囲
U_INF, CHORD = 30.0, 1.0
CAMERA = dict(CameraPosition=[1.8, -3.0, 0.6], CameraFocalPoint=[0.6, 0.0, 0.0], CameraViewUp=[0.0, 0.0, 1.0])

ap = argparse.ArgumentParser()
ap.add_argument("case")
ap.add_argument("--out", default="docs/figures/les_paraview_t1")
ap.add_argument("--tmin", type=float, default=0.0)
ap.add_argument("--tmax", type=float, default=1.0)
ap.add_argument("--fps", type=int, default=25)
ap.add_argument("--only", type=int, default=None, help="この番号のフレームだけ描く（試し描き用）")
a = ap.parse_args()

if "paraview" not in sys.modules and os.environ.get("_PVPYTHON_MODE") != "1":
    env = dict(os.environ, _PVPYTHON_MODE="1")
    rc = subprocess.run([PV_PYTHON, "--force-offscreen-rendering", __file__] + sys.argv[1:], env=env).returncode
    if rc == 0 and a.only is None:
        name = os.path.basename(os.path.normpath(a.case))
        mp4 = os.path.join(a.out, f"{name}_Q2000.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps),
                        "-i", os.path.join(a.out, "frame_%04d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", mp4], check=True)
        print(f"動画: {mp4}")
    sys.exit(rc)

# ── 以下は pvpython 内 ────────────────────────────────────────────────
import paraview.simple as pvs

pvs._DisableFirstRenderCameraReset()
os.makedirs(a.out, exist_ok=True)
foam = os.path.join(os.path.abspath(a.case), "case.foam")
open(foam, "a").close()

reader = pvs.OpenFOAMReader(FileName=foam)
reader.MeshRegions = ["internalMesh"]
reader.CellArrays = ["U", "p"]
reader.UpdatePipelineInformation()     # セル→点の補間は既定で有効（Q を点データで求める）
times = [t for t in reader.TimestepValues if a.tmin <= t <= a.tmax and t > 0]
print(f"{len(times)} 時刻: {times[0]:.4f} → {times[-1]:.4f} s", flush=True)

# リーダーの自動セル→点変換は U しか点データにしないので、p も含めて明示的に変換する
c2p = pvs.CellDatatoPointData(Input=reader)
c2p.ProcessAllArrays = 1
grad = pvs.Gradient(Input=c2p)
grad.ScalarArray = ["POINTS", "U"]
grad.ComputeGradient = 0
grad.ComputeQCriterion = 1
grad.QCriterionArrayName = "Q"

iso = pvs.Contour(Input=grad)
iso.ContourBy = ["POINTS", "Q"]
iso.Isosurfaces = [Q_ISO_VALUE]
iso.ComputeNormals = True

view = pvs.CreateView("RenderView")
view.ViewSize = [1920, 1080]
for k, v in CAMERA.items():
    setattr(view, k, v)

p_lut = pvs.GetColorTransferFunction("p")
p_lut.ApplyPreset("Cool to Warm", True)
p_lut.RescaleTransferFunction(P_MIN, P_MAX)
p_lut.AutomaticRescaleRangeMode = "Never"

disp = pvs.Show(iso, view)
pvs.ColorBy(disp, ("POINTS", "p"))
disp.LookupTable = p_lut
disp.Representation = "Surface"
disp.Specular = 0.2; disp.Ambient = 0.3; disp.Diffuse = 0.7
bar = pvs.GetScalarBar(p_lut, view)
bar.Title = "p [m²/s²]"; bar.ComponentTitle = ""; bar.Visibility = 1

label = pvs.Text(Text="")
ldisp = pvs.Show(label, view)
ldisp.WindowLocation = "Upper Left Corner"
ldisp.FontSize = 28

t_total = 0.0
for i, t in enumerate(times):
    if a.only is not None and i != a.only:
        continue
    out_png = os.path.join(a.out, f"frame_{i:04d}.png")
    if os.path.exists(out_png) and a.only is None:
        continue
    t0 = time.time()
    label.Text = f"{os.path.basename(os.path.normpath(a.case))}   t = {t:.3f} s  (t·U/c = {t * U_INF / CHORD:.1f})   Q = {Q_ISO_VALUE:.0f}"
    view.ViewTime = t
    for k, v in CAMERA.items():
        setattr(view, k, v)
    pvs.Render(view)
    p_lut.RescaleTransferFunction(P_MIN, P_MAX)     # ColorBy/初回描画で自動調整されるので毎回固定し直す
    pvs.Render(view)
    pvs.SaveScreenshot(out_png, view, ImageResolution=[1920, 1080])
    dt = time.time() - t0
    t_total += dt
    print(f"  [{i + 1}/{len(times)}] t={t:.4f}  {dt:.1f}s", flush=True)

print(f"完了: 合計 {t_total:.0f}s → {os.path.abspath(a.out)}")
