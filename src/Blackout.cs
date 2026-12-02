using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;

namespace Sedimented
{
    /// <summary>
    /// The local client's side of a blackout: the lights around her go out, the flashlight is put away, the screen
    /// darkens so only what is right in front of you is visible, and this client's own player is watched for movement.
    /// </summary>
    internal static class Blackout
    {
        public static bool Active;
        public static float Duration;
        private static SedimentedAI owner;
        private static bool inRound;
        private static Vector3 startPos;
        private static bool reported;
        private static float sinceStart;
        private static readonly List<(Light light, float intensity, bool enabled)> dimmed = new List<(Light, float, bool)>();
        // the game's LightManager rewrites prop light intensities every frame from PropLight.originalIntensity,
        // so those are switched off through their own fields rather than the Light component
        private static readonly List<(PropLight pl, float original, bool wasOff)> props = new List<(PropLight, float, bool)>();
        private static readonly List<(PropLightEmission pe, Color original, bool wasOff)> emissions = new List<(PropLightEmission, Color, bool)>();
        private static readonly int EmissionColorId = Shader.PropertyToID("_EmissionColor");
        private static Light[] allLights = new Light[0];
        private static float lightsScannedAt = -100f;
        private static Canvas canvas;
        private static RawImage shade;
        private static float shadeTarget;
        private static float flash;
        private static float flickerLeft;
        private static float flickerNext;

        public static void Begin(SedimentedAI who, Vector3 at, float duration, bool playerInRound)
        {
            Duration = duration;
            PlayerAvatar me = PlayerAvatar.instance;
            if (!me) return;
            owner = who;
            inRound = playerInRound;
            startPos = me.transform.position;
            reported = false; sinceStart = 0f;
            // only clients near her see the lights go out; everyone in range gets the shade
            bool near = Vector3.Distance(me.transform.position, at) <= Plugin.Range.Value * 1.6f;
            if (!near) return;
            Active = true;
            DimLights(at);
            flickerLeft = 0.6f; flickerNext = 0f;
            EnsureCanvas();
            shadeTarget = Plugin.ShadeStrength.Value;
        }

        public static void End()
        {
            if (!Active && dimmed.Count == 0) { owner = null; inRound = false; return; }
            Active = false; inRound = false; owner = null; caught = false;
            RestoreLights();
            shadeTarget = 0f;
            var fc = FlashlightController.Instance;
            if (fc) fc.hideFlashlight = false;
        }

        private static bool caught;
        /// <summary>The red lock ends with the death: back to the plain dark.</summary>
        public static void CaughtOver() { caught = false; }
        /// <summary>Someone was detected. The caught player's own screen turns red and lifts so they see her; others get a brief flash.</summary>
        public static void Flash(bool me)
        {
            if (!me) { flash = 1f; return; }
            caught = true;                                     // the room stays dark; only the screen dim lifts
        }

        /// <summary>Runs every frame from the plugin.</summary>
        public static void Tick()
        {
            float dt = Time.deltaTime;
            // flicker, then dark
            if (Active && flickerLeft > 0f)
            {
                flickerLeft -= dt; flickerNext -= dt;
                if (flickerNext <= 0f)
                {
                    flickerNext = Random.Range(0.05f, 0.14f); bool on = Random.value < 0.5f;
                    foreach (var d in dimmed) if (d.light) d.light.enabled = on && d.enabled;
                    foreach (var p in props) if (p.pl && p.pl.lightComponent) p.pl.lightComponent.intensity = on ? p.original : 0f;
                }
                if (flickerLeft <= 0f)
                {
                    foreach (var d in dimmed) if (d.light) d.light.enabled = false;
                    foreach (var p in props) if (p.pl && p.pl.lightComponent) p.pl.lightComponent.intensity = 0f;
                }
            }
            var fc = FlashlightController.Instance;
            if (fc && Active) fc.hideFlashlight = flickerLeft <= 0f;
            if (Active && LevelMusic.instance) LevelMusic.instance.Interrupt(3f);
            // the shade
            if (shade)
            {
                float a = shade.color.a;
                float want = shadeTarget * (Active && flickerLeft > 0f ? 0.3f : 1f);
                a = want > a ? want : Mathf.MoveTowards(a, want, dt * 1.5f);          // off like a switch, back on gently
                if (flash > 0f) { flash = Mathf.MoveTowards(flash, 0f, dt * 2.5f); }
                if (caught) { shade.color = new Color(0.7f, 0f, 0f, 0.5f); shade.enabled = true; return; }   // the dark lifts; a strong red cast remains
                shade.color = new Color(flash * 0.6f, 0f, 0f, Mathf.Clamp01(a + flash * 0.4f));
                shade.enabled = shade.color.a > 0.005f;
            }
            // movement watch
            if (!Active || !inRound || reported || flickerLeft > 0f) return;
            sinceStart += dt;
            PlayerAvatar me = PlayerAvatar.instance;
            if (!me || me.deadSet || me.isTumbling || !owner) return;
            if (sinceStart < Plugin.SettleSeconds.Value) return;                       // you may still finish your step after the lights go out
            // it is your own input that gives you away, not being shoved: movement keys, jump, or the tumble key
            bool moving = Mathf.Abs(SemiFunc.InputMovementX()) > 0.15f || Mathf.Abs(SemiFunc.InputMovementY()) > 0.15f
                          || SemiFunc.InputDown(InputKey.Jump) || SemiFunc.InputDown(InputKey.Tumble);
            if (moving) { reported = true; owner.ReportMoved(); }
        }

        private static void DimLights(Vector3 at)
        {
            RestoreLights();
            float r = Plugin.Range.Value * Plugin.LightRadiusFactor.Value;
            LightManager lm = LightManager.instance;
            int n = 0;
            if (lm)
            {
                foreach (PropLight pl in lm.propLights)
                {
                    if (!pl || !pl.lightComponent || Vector3.Distance(pl.transform.position, at) > r) continue;
                    props.Add((pl, pl.originalIntensity, pl.turnedOff));
                    pl.originalIntensity = 0f; pl.lightComponent.intensity = 0f; pl.turnedOff = true;
                    if (pl.hasHalo && pl.halo) pl.halo.enabled = false;
                    n++;
                }
                foreach (PropLightEmission pe in lm.propEmissions)
                {
                    if (!pe || !pe.material || Vector3.Distance(pe.transform.position, at) > r) continue;
                    emissions.Add((pe, pe.originalEmission, pe.turnedOff));
                    pe.originalEmission = Color.black; pe.material.SetColor(EmissionColorId, Color.black); pe.turnedOff = true;
                }
            }
            // anything else that glows and is not a player's (item lights, lamps without a PropLight)
            if (Time.time - lightsScannedAt > 5f) { allLights = Object.FindObjectsByType<Light>(FindObjectsSortMode.None); lightsScannedAt = Time.time; }
            foreach (Light l in allLights)
            {
                if (!l || !l.enabled || l.type == LightType.Directional) continue;
                if (l.GetComponent<PropLight>()) continue;
                if (Vector3.Distance(l.transform.position, at) > r) continue;
                if (l.GetComponentInParent<PlayerAvatar>() || l.GetComponentInParent<FlashlightController>()) continue;
                if (owner && l.transform.IsChildOf(owner.transform.root)) continue;
                dimmed.Add((l, l.intensity, true));
            }
            Plugin.Log.LogInfo("blackout: " + n + " prop lights, " + emissions.Count + " emissive props, " + dimmed.Count + " other lights within " + r.ToString("0") + " m");
        }

        private static void RestoreLights()
        {
            foreach (var d in dimmed) if (d.light) { d.light.enabled = d.enabled; d.light.intensity = d.intensity; }
            dimmed.Clear();
            foreach (var p in props)
            {
                if (!p.pl) continue;
                p.pl.originalIntensity = p.original; p.pl.turnedOff = p.wasOff;
                if (p.pl.lightComponent && p.pl.gameObject.activeInHierarchy) p.pl.lightComponent.intensity = p.original;
                if (p.pl.hasHalo && p.pl.halo) p.pl.halo.enabled = !p.wasOff;
            }
            props.Clear();
            foreach (var e in emissions)
            {
                if (!e.pe || !e.pe.material) continue;
                e.pe.originalEmission = e.original; e.pe.turnedOff = e.wasOff; e.pe.material.SetColor(EmissionColorId, e.original);
            }
            emissions.Clear();
        }

        private static void EnsureCanvas()
        {
            if (canvas) return;
            var go = new GameObject("Sedimented Blackout Canvas");
            Object.DontDestroyOnLoad(go);
            canvas = go.AddComponent<Canvas>();
            canvas.renderMode = RenderMode.ScreenSpaceOverlay; canvas.sortingOrder = 5000;
            var img = new GameObject("Shade"); img.transform.SetParent(go.transform, false);
            shade = img.AddComponent<RawImage>();
            shade.texture = RadialTexture(); shade.raycastTarget = false;
            shade.color = new Color(0, 0, 0, 0);
            var rt = shade.rectTransform; rt.anchorMin = Vector2.zero; rt.anchorMax = Vector2.one; rt.offsetMin = Vector2.zero; rt.offsetMax = Vector2.zero;
        }

        /// <summary>Opaque at the edges, a little clearer in the middle, so only what is right in front of you shows.</summary>
        private static Texture2D RadialTexture()
        {
            const int n = 256;
            var t = new Texture2D(n, n, TextureFormat.RGBA32, false) { wrapMode = TextureWrapMode.Clamp };
            var px = new Color32[n * n];
            for (int y = 0; y < n; y++)
                for (int x = 0; x < n; x++)
                {
                    float dx = (x + 0.5f) / n - 0.5f, dy = (y + 0.5f) / n - 0.5f;
                    float r = Mathf.Sqrt(dx * dx + dy * dy) / 0.5f;
                    float a = Mathf.Lerp(0.72f, 1f, Mathf.SmoothStep(0f, 1f, Mathf.Clamp01((r - 0.15f) / 0.6f)));
                    px[y * n + x] = new Color32(0, 0, 0, (byte)(a * 255));
                }
            t.SetPixels32(px); t.Apply();
            return t;
        }
    }
}
