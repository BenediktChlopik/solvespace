//-----------------------------------------------------------------------------
// Picture for the AI review loop in the GUI: an isometric view of the current
// part, rendered off-screen with cairo. The window's own view is left alone.
//
// SPDX-License-Identifier: Unlicense
//-----------------------------------------------------------------------------
#include "solvespace.h"
#include "ai.h"

namespace SolveSpace {

void AiGuiRegisterRender() {
    AiSetRenderHook([](const std::string &pngPath, std::string *err) {
        // Remember the user's view and put it back afterwards.
        Vector right = SS.GW.projRight, up = SS.GW.projUp, offset = SS.GW.offset;
        double scale = SS.GW.scale;

        SS.GenerateAll(SolveSpaceUI::Generate::ALL);   // the part may not be drawn yet

        // The window draws the solid through a GL batch; the cairo canvas needs the plain path.
        std::shared_ptr<BatchCanvas> persistent = SS.GW.persistentCanvas;
        SS.GW.persistentCanvas = nullptr;

        Camera camera = {};
        camera.pixelRatio = 1;
        camera.gridFit    = true;
        camera.width      = 512;
        camera.height     = 512;
        camera.projRight  = Vector::From(0.707, 0.000, -0.707);
        camera.projUp     = Vector::From(-0.408, 0.816, -0.408);
        SS.GW.projRight   = camera.projRight;
        SS.GW.projUp      = camera.projUp;
        SS.GW.scale       = SS.GW.ZoomToFit(camera);
        camera.scale      = SS.GW.scale;
        camera.offset     = SS.GW.offset;

        CairoPixmapRenderer pixmapCanvas;
        pixmapCanvas.antialias = true;
        pixmapCanvas.SetLighting(SS.GW.GetLighting());
        pixmapCanvas.SetCamera(camera);
        pixmapCanvas.Init();
        pixmapCanvas.StartFrame();
        SS.GW.Draw(&pixmapCanvas);
        pixmapCanvas.FlushFrame();
        pixmapCanvas.FinishFrame();
        bool ok = pixmapCanvas.ReadFrame()->WritePng(Platform::Path::From(pngPath), /*flip=*/true);
        pixmapCanvas.Clear();

        SS.GW.persistentCanvas = persistent;
        SS.GW.persistentDirty  = true;
        SS.GW.projRight = right;
        SS.GW.projUp    = up;
        SS.GW.offset    = offset;
        SS.GW.scale     = scale;
        if(!ok) *err = "cannot write the picture";
        return ok;
    });
}

} // namespace SolveSpace
