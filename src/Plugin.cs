using System;
using System.IO;
using System.Text;
using BepInEx;
using BepInEx.Configuration;
using BepInEx.Logging;
using HarmonyLib;
using UnityEngine;

namespace Sedimented
{
    /// <summary>The Sedimented: a red light / green light enemy for R.E.P.O.</summary>
    [BepInPlugin(Guid, Name, Version)]
    [BepInDependency("REPOLib", BepInDependency.DependencyFlags.HardDependency)]
    public class Plugin : BaseUnityPlugin
    {
        public const string Guid = "bigbootyteam.thesedimented";
        public const string Name = "TheSedimented";
        public const string Version = "1.0.1";
        public const float BodyHeight = 2.4f;     // her physics capsule; the model's feet sit at its bottom

        internal static Plugin Instance;
        internal static ManualLogSource Log;
        internal static GameObject ModelPrefab;
        internal static Texture2D Atlas;
        internal static Texture2D NormalMap;
        internal static Texture2D SheenMask;      // grey: 1 on the gold, 0.36 elsewhere (optional)
        internal static ConfigEntry<float> GoldSheen;
        internal static Shader GameShader;

        // spawning
        internal static ConfigEntry<int> Health;
        internal static ConfigEntry<int> Difficulty;
        internal static ConfigEntry<float> Rarity;
        internal static ConfigEntry<bool> AlwaysSpawn;
        // movement
        internal static ConfigEntry<float> WalkSpeed;
        internal static ConfigEntry<float> ChaseSpeed;
        internal static ConfigEntry<int> TouchDamage;
        // the game
        internal static ConfigEntry<bool> TeleportToPlayers;
        internal static ConfigEntry<float> TeleportAfter;
        internal static ConfigEntry<float> Range;
        internal static ConfigEntry<float> ShhMin;
        internal static ConfigEntry<float> ShhMax;
        internal static ConfigEntry<float> ShhGrace;
        internal static ConfigEntry<float> BlackoutMin;
        internal static ConfigEntry<float> BlackoutMax;
        internal static ConfigEntry<float> MoveThreshold;
        internal static ConfigEntry<bool> InstantKill;
        internal static ConfigEntry<int> CaughtDamage;
        internal static ConfigEntry<float> DetectedDelay;
        internal static ConfigEntry<float> SettleSeconds;
        internal static ConfigEntry<bool> FreezeOthers;
        internal static ConfigEntry<float> LightRadiusFactor;
        internal static ConfigEntry<float> ShadeStrength;
        // audio
        internal static ConfigEntry<float> MusicVolume;
        internal static ConfigEntry<float> VoiceVolume;
        // testing
        internal static ConfigEntry<KeyboardShortcut> PreviewKey;
        internal static ConfigEntry<float> SpawnDistance;

        private void Awake()
        {
            Instance = this; Log = Logger;
            Health = Config.Bind("Spawning", "Health", 400, new ConfigDescription("Damage it takes to kill her.", new AcceptableValueRange<int>(50, 5000)));
            Difficulty = Config.Bind("Spawning", "Tier", 2, new ConfigDescription("Which enemy tier she spawns in (1 weakest, 3 strongest).", new AcceptableValueRange<int>(1, 3)));
            Rarity = Config.Bind("Spawning", "SpawnRarity", 80f, new ConfigDescription("How likely she is to be picked in her tier (most vanilla enemies use 100).", new AcceptableValueRange<float>(1f, 100f)));
            AlwaysSpawn = Config.Bind("Spawning", "AlwaysSpawn", false, "Every level has a Sedimented (for testing).");
            WalkSpeed = Config.Bind("Movement", "RoamSpeed", 1.4f, "Roaming speed.");
            ChaseSpeed = Config.Bind("Movement", "HuntSpeed2", 2.0f, "Hunting speed. About a walking pace: you have to sprint to get away from her, and the stop-still rounds are the real threat.");
            TouchDamage = Config.Bind("Movement", "TouchDamage", 35, "Damage when she reaches you during green light (0 = she only kills during blackouts).");
            GoldSheen = Config.Bind("Look", "GoldSheen", 0.6f, "How much the gold patches catch the light (0 = matte like the rest, 1 = full sheen). Not a glow: nothing shows in the dark.");
            TeleportToPlayers = Config.Bind("Movement", "TeleportToPlayers", true, "Like Limbus: when nobody has been near her for a while she appears near a player, out of their sight.");
            TeleportAfter = Config.Bind("Movement", "TeleportAfterSeconds", 45f, "How long she must be alone before she teleports.");
            Range = Config.Bind("Game", "Range", 15f, "Metres. If you can hear her music you are in range (about one and a half rooms).");
            ShhGrace = Config.Bind("Game", "GraceSeconds", 4f, "Someone must have been in range this long before she can start a round.");
            ShhMin = Config.Bind("Game", "ShhGapMin", 4f, "Shortest time between the end of one round and the next shh (seconds).");
            ShhMax = Config.Bind("Game", "ShhGapMax2", 15f, "Longest time between rounds (seconds).");
            BlackoutMin = Config.Bind("Game", "BlackoutMin", 4f, "Shortest blackout (seconds).");
            BlackoutMax = Config.Bind("Game", "BlackoutMax", 6.5f, "Longest blackout (seconds).");
            MoveThreshold = Config.Bind("Game", "MoveThreshold", 0.12f, "(unused since movement is read from your input, not your position)");
            InstantKill = Config.Bind("Game", "InstantKill", true, "Moving during the blackout kills outright.");
            CaughtDamage = Config.Bind("Game", "CaughtDamage", 100, "Damage instead, when InstantKill is off.");
            FreezeOthers = Config.Bind("Game", "FreezeOtherEnemies", true, "The blackout also freezes every other enemy within her range, so standing still is genuinely safe.");
            SettleSeconds = Config.Bind("Game", "SettleSeconds", 0.4f, "Seconds after the lights go out during which moving is still allowed.");
            DetectedDelay = Config.Bind("Game", "SpottedToDeath", 0.7f, "Seconds between being spotted and the death.");
            LightRadiusFactor = Config.Bind("Blackout", "LightRadiusFactor", 1.2f, "Lights within Range x this go out.");
            ShadeStrength = Config.Bind("Blackout", "ShadeStrength", 0.92f, "How dark the screen gets (0-1).");
            MusicVolume = Config.Bind("Audio", "MusicVolume", 0.8f, "Her theme while she hunts.");
            VoiceVolume = Config.Bind("Audio", "VoiceVolume", 1.0f, "The shh / detected / lights sounds.");
            PreviewKey = Config.Bind("Testing", "PreviewModelKey", new KeyboardShortcut(KeyCode.F4), "Spawns a static copy of her model in front of you (no AI). Shift removes them. Use ModTestKit's F6 to spawn the real enemy.");
            SpawnDistance = Config.Bind("Testing", "PreviewDistance", 4f, "How far in front of you the preview appears.");

            string dir = Path.GetDirectoryName(Info.Location);
            string bundlePath = Path.Combine(dir, "sedimented");
            if (!File.Exists(bundlePath)) { Log.LogError("asset bundle not found: " + bundlePath); return; }
            AssetBundle bundle = AssetBundle.LoadFromFile(bundlePath);
            if (bundle == null) { Log.LogError("failed to load asset bundle " + bundlePath); return; }
            ModelPrefab = bundle.LoadAsset<GameObject>("Assets/Sedimented/Sedimented.prefab");
            Atlas = bundle.LoadAsset<Texture2D>("Assets/Sedimented/sedimented_atlas.png");
            NormalMap = bundle.LoadAsset<Texture2D>("Assets/Sedimented/sedimented_normal.png");   // optional
            SheenMask = bundle.LoadAsset<Texture2D>("Assets/Sedimented/sedimented_mask.png");     // optional
            if (ModelPrefab == null || Atlas == null) { Log.LogError("prefab or atlas missing from bundle; assets: " + string.Join(", ", bundle.GetAllAssetNames())); return; }
            StartCoroutine(Sounds.LoadAll(dir));
            StartCoroutine(WarmAtlas());
            new Harmony(Guid).PatchAll(typeof(Patches));
            Log.LogInfo(Name + " " + Version + " loaded; she is registered when the enemy director wakes up.");
        }

        /// <summary>Blits the atlas for a few seconds so its full mip chain is uploaded before she is ever drawn.</summary>
        private System.Collections.IEnumerator WarmAtlas()
        {
            var rt = RenderTexture.GetTemporary(64, 64, 0);
            for (int i = 0; i < 300; i++) { if (Atlas) Graphics.Blit(Atlas, rt); yield return null; }
            RenderTexture.ReleaseTemporary(rt);
        }

        private RenderTexture warmRt;

        private void Update()
        {
            Blackout.Tick();
            // keep the atlas and normal map resident on the GPU: a 64x64 off-screen blit every frame costs nothing,
            // and without it she can show up as a bare white shape for a few seconds after spawning while the
            // 4096x4096 textures are (re)uploaded
            if (Atlas)
            {
                if (!warmRt) warmRt = new RenderTexture(64, 64, 0);
                Graphics.Blit(Atlas, warmRt);
                if (NormalMap) Graphics.Blit(NormalMap, warmRt);
                if (SheenMask) Graphics.Blit(SheenMask, warmRt);
            }
            if (ModelPrefab == null || !PreviewKey.Value.IsDown()) return;
            if (Input.GetKey(KeyCode.LeftShift) || Input.GetKey(KeyCode.RightShift))
            {
                foreach (var s in FindObjectsByType<SedimentedIdle>(FindObjectsSortMode.None)) if (!s.GetComponentInParent<Enemy>()) Destroy(s.transform.root.gameObject);
                return;
            }
            PlayerAvatar player = PlayerAvatar.instance;
            if (player == null) { Log.LogWarning("no player avatar yet; join a level first"); return; }
            Transform cam = Camera.main != null ? Camera.main.transform : player.transform;
            Vector3 fwd = cam.forward; fwd.y = 0f; fwd.Normalize();
            Vector3 pos = player.transform.position + fwd * SpawnDistance.Value;
            if (Physics.Raycast(pos + Vector3.up * 2f, Vector3.down, out RaycastHit hit, 10f, LayerMask.GetMask("Default"))) pos = hit.point;
            GameObject go = Instantiate(ModelPrefab, pos, Quaternion.LookRotation(-fwd, Vector3.up));
            go.name = "The Sedimented (preview)";
            ApplyGameLook(go);
            go.AddComponent<SedimentedIdle>();
        }

        /// <summary>Re-targets the bundled Standard material onto the game's own opaque shader so she is lit like everything else.</summary>
        internal static void ApplyGameLook(GameObject go)
        {
            if (GameShader == null)
            {
                foreach (Shader sh in Resources.FindObjectsOfTypeAll<Shader>())
                {
                    if (sh.name.IndexOf("Fresnel", StringComparison.OrdinalIgnoreCase) >= 0 && sh.name.IndexOf("Opaque", StringComparison.OrdinalIgnoreCase) >= 0) { GameShader = sh; break; }
                }
                if (GameShader == null) { Log.LogWarning("game shader not found; keeping the bundled material"); return; }
                var sb = new StringBuilder();
                for (int i = 0; i < GameShader.GetPropertyCount(); i++) sb.Append(GameShader.GetPropertyName(i)).Append(' ');
                Log.LogInfo("using shader \"" + GameShader.name + "\": " + sb);
            }
            foreach (Renderer r in go.GetComponentsInChildren<Renderer>(true))
            {
                // The bundled material references Unity's Standard shader, which this URP game does not ship,
                // so its texture cannot be read back through the material: use the atlas loaded from the bundle.
                Texture tex = Atlas;
                Material m = new Material(GameShader) { name = "Sedimented (game)" };
                foreach (string prop in new[] { "_BaseTexture", "_BaseMap", "_MainTex" })
                    if (m.HasProperty(prop)) { m.SetTexture(prop, tex); break; }
                if (m.HasProperty("_BaseColor")) m.SetColor("_BaseColor", Color.white);
                if (m.HasProperty("_EmissionColor")) m.SetColor("_EmissionColor", Color.black);
                if (m.HasProperty("_EmissionTexture")) m.SetTexture("_EmissionTexture", Texture2D.whiteTexture);   // the shader multiplies emission by this; empty = black, so the hurt flash never showed
                float sheen = GoldSheen != null ? Mathf.Clamp01(GoldSheen.Value) : 0f;
                if (SheenMask && sheen > 0f && m.HasProperty("_SmoothnessTexture"))
                {
                    // the mask is 1 on the gold and 0.36 elsewhere, so the gold alone gets the full values (a sheen under light, no glow)
                    m.SetTexture("_SmoothnessTexture", SheenMask); if (m.HasProperty("_MetallicTexture")) m.SetTexture("_MetallicTexture", SheenMask);
                    if (m.HasProperty("_Smoothness")) m.SetFloat("_Smoothness", 0.25f + 0.55f * sheen);
                    if (m.HasProperty("_Metallic")) m.SetFloat("_Metallic", 0.6f * sheen);
                }
                else
                {
                    if (m.HasProperty("_Metallic")) m.SetFloat("_Metallic", 0f);
                    if (m.HasProperty("_Smoothness")) m.SetFloat("_Smoothness", 0.25f);
                }
                if (NormalMap && m.HasProperty("_NormalTexture")) { m.SetTexture("_NormalTexture", NormalMap); if (m.HasProperty("_NormalStrength")) m.SetFloat("_NormalStrength", 1f); }
                else if (m.HasProperty("_NormalStrength")) m.SetFloat("_NormalStrength", 0f);
                if (m.HasProperty("_TilingX")) m.SetFloat("_TilingX", 1f);
                if (m.HasProperty("_TilingY")) m.SetFloat("_TilingY", 1f);
                if (m.HasProperty("_OffsetX")) m.SetFloat("_OffsetX", 0f);
                if (m.HasProperty("_OffsetY")) m.SetFloat("_OffsetY", 0f);
                r.sharedMaterial = m;
                Log.LogInfo("material set: texture " + (tex != null ? tex.name + " " + tex.width + "x" + tex.height : "NULL") + ", fresnel colour " + (m.HasProperty("_FresnelColor") ? m.GetColor("_FresnelColor").ToString() : "n/a"));
            }
        }
    }

    /// <summary>Tiny procedural idle so the rig visibly works: hip sway, skirt follow-through, head bob, fan waving.</summary>
    public class SedimentedIdle : MonoBehaviour
    {
        private Transform hips, spine, chest, head, bun, skirt1, skirt2, skirt3, upperR, lowerR, handR, fan, upperL, lowerL, rib1, rib2;
        private float t;
        public bool frozen;      // red light: she holds perfectly still
        public float walk;       // 0..1, how fast she is walking (drives the skirt sway)
        public float attackTime = -1f;   // seconds into the fan swipe, or negative when not attacking
        public bool stunned;             // slumped: chest and head down, arms hanging, fan lowered
        private float slump;
        private bool wasStunned;
        private float recover;           // seconds since the stun ended (drives the stand-up ease)
        private const float RecoverSeconds = 1.4f;
        public const float SwipeLength = 1.3f;

        // ---- the fan swipe: keyframes in model space (x = pitch, y = yaw, z = roll), per bone
        private struct Key { public float t; public Vector3 chest, spine, hips, upper, lower, hand, head; }
        private static readonly Key[] Swipe =
        {
            // rest
            new Key { t = 0.00f },
            // wind-up: twist away, lean back, fan arm drawn up and back over the shoulder
            new Key { t = 0.42f, chest = new Vector3(-12f, 28f, 0f), spine = new Vector3(-4f, 10f, 0f), hips = new Vector3(0f, 6f, 0f),
                      upper = new Vector3(40f, 0f, 75f), lower = new Vector3(-20f, 0f, 0f), hand = new Vector3(-20f, 0f, 0f), head = new Vector3(-5f, -20f, 0f) },
            // mid-strike: lunge forward, arm straightening as it comes over
            new Key { t = 0.58f, chest = new Vector3(28f, -8f, 0f), spine = new Vector3(10f, -4f, 0f), hips = new Vector3(4f, -4f, 0f),
                      upper = new Vector3(-25f, 0f, 20f), lower = new Vector3(120f, 0f, 0f), hand = new Vector3(10f, 0f, 0f), head = new Vector3(15f, 5f, 0f) },
            // low point: chest down, straight arm sweeping low across to her left
            new Key { t = 0.74f, chest = new Vector3(38f, -36f, 0f), spine = new Vector3(14f, -12f, 0f), hips = new Vector3(6f, -8f, 0f),
                      upper = new Vector3(-62f, 0f, -42f), lower = new Vector3(150f, 0f, 0f), hand = new Vector3(25f, 0f, 0f), head = new Vector3(20f, 15f, 0f) },
            // follow-through, then back to rest
            new Key { t = 0.92f, chest = new Vector3(22f, -30f, 0f), spine = new Vector3(8f, -10f, 0f), hips = new Vector3(3f, -6f, 0f),
                      upper = new Vector3(-40f, 0f, -30f), lower = new Vector3(110f, 0f, 0f), hand = new Vector3(10f, 0f, 0f), head = new Vector3(10f, 10f, 0f) },
            new Key { t = SwipeLength },
        };
        private static float Smooth(float x) { x = Mathf.Clamp01(x); return x * x * (3f - 2f * x); }
        private static Vector3 Sample(float t, System.Func<Key, Vector3> pick)
        {
            for (int i = 0; i < Swipe.Length - 1; i++)
            {
                if (t > Swipe[i + 1].t) continue;
                float f = Smooth((t - Swipe[i].t) / Mathf.Max(1e-4f, Swipe[i + 1].t - Swipe[i].t));
                return Vector3.Lerp(pick(Swipe[i]), pick(Swipe[i + 1]), f);
            }
            return Vector3.zero;
        }
        private static void Blend(Transform b, Vector3 idle, Vector3 pose, float w) { if (b != null) b.localRotation = Quaternion.Slerp(Quaternion.Euler(idle), Quaternion.Euler(pose), w); }

        private void Start()
        {
            hips = Find("Hips"); spine = Find("Spine"); chest = Find("Chest"); head = Find("Head"); bun = Find("HairBun");
            skirt1 = Find("Skirt_1"); skirt2 = Find("Skirt_2"); skirt3 = Find("Skirt_3");
            upperR = Find("UpperArm_R"); lowerR = Find("LowerArm_R"); handR = Find("Hand_R"); fan = Find("Fan");
            upperL = Find("UpperArm_L"); lowerL = Find("LowerArm_L"); rib1 = Find("Streamer_1"); rib2 = Find("Streamer_2");
            t = UnityEngine.Random.Range(0f, 10f);
        }

        private Transform Find(string n)
        {
            foreach (Transform c in GetComponentsInChildren<Transform>(true)) if (c.name == n) return c;
            Plugin.Log.LogWarning("bone not found: " + n); return null;
        }

        private static void Rot(Transform b, float x, float y, float z) { if (b != null) b.localRotation = Quaternion.Euler(x, y, z); }

        private void Update()
        {
            if (frozen) return;
            t += Time.deltaTime * (1f + walk * 1.5f);
            float sway = Mathf.Sin(t * 1.1f) * (1f + walk * 1.2f);   // slow side-to-side, bigger while walking
            float breathe = Mathf.Sin(t * 1.7f);
            // the swipe crossfades over the idle motion: in over 0.12 s, out over the last 0.3 s
            float at = attackTime; float w = 0f;
            if (at >= 0f && at <= SwipeLength) w = Smooth(at / 0.12f) * Smooth((SwipeLength - at) / 0.3f);

            Blend(hips, new Vector3(0f, 0f, sway * 2.5f), Sample(at, k => k.hips), w);
            Rot(skirt1, 0f, 0f, -sway * 1.5f);
            Rot(skirt2, 0f, 0f, -Mathf.Sin(t * 1.1f - 0.5f) * 1.5f);
            Rot(skirt3, 0f, 0f, -Mathf.Sin(t * 1.1f - 1.0f) * 1.0f);
            Blend(spine, new Vector3(breathe * 1.0f, 0f, -sway * 1.0f), Sample(at, k => k.spine), w);
            Blend(chest, new Vector3(breathe * 1.5f, 0f, 0f), Sample(at, k => k.chest), w);
            Blend(head, new Vector3(Mathf.Sin(t * 0.7f) * 3f, Mathf.Sin(t * 0.45f) * 10f, -sway * 2f), Sample(at, k => k.head), w);
            Rot(bun, 0f, 0f, Mathf.Sin(t * 1.1f - 0.6f) * 3f);
            // fan arm: small wrist flicks plus a slow drift at rest; the swipe keys take over while attacking
            float flick = Mathf.Sin(t * 4.5f) * 6f;
            Blend(upperR, new Vector3(Mathf.Sin(t * 0.9f) * 3f, 0f, Mathf.Sin(t * 0.6f) * 3f), Sample(at, k => k.upper), w);
            Blend(lowerR, new Vector3(0f, 0f, Mathf.Sin(t * 0.9f + 1f) * 4f), Sample(at, k => k.lower), w);
            Blend(handR, new Vector3(flick, 0f, flick * 0.5f), Sample(at, k => k.hand), w);
            Rot(fan, 0f, Mathf.Sin(t * 4.5f + 0.4f) * 5f, 0f);
            Rot(rib1, Mathf.Sin(t * 2.3f) * 6f, 0f, Mathf.Sin(t * 1.9f) * 5f);
            Rot(rib2, Mathf.Sin(t * 2.3f - 0.7f) * 8f, 0f, Mathf.Sin(t * 1.9f - 0.6f) * 7f);
            Rot(upperL, 0f, 0f, breathe * 1.5f);
            Rot(lowerL, Mathf.Sin(t * 0.8f) * 2f, 0f, 0f);
            // stun: the slump is laid over whatever the idle and swipe produced: down over 0.4 s, up over RecoverSeconds
            if (stunned && !wasStunned) { Plugin.Log.LogInfo("stun: slump begins (slump " + slump.ToString("0.00") + ")"); }
            if (!stunned && wasStunned) { recover = 0f; Plugin.Log.LogInfo("stun: over, standing up from slump " + slump.ToString("0.00")); }
            wasStunned = stunned;
            if (stunned) slump = Mathf.MoveTowards(slump, 1f, Time.deltaTime * 2.5f);
            else if (slump > 0f)
            {
                recover += Time.deltaTime;
                slump = Mathf.Min(slump, 1f - Smooth(recover / RecoverSeconds));   // eased stand-up, never faster than the timer
                if (slump <= 0.001f) { slump = 0f; Plugin.Log.LogInfo("stun: upright after " + recover.ToString("0.00") + " s"); }
            }
            if (slump > 0.001f)
            {
                float s = Smooth(slump);
                Over(hips, new Vector3(6f, 0f, 8f), s);
                Over(spine, new Vector3(28f, 0f, -6f), s);
                Over(chest, new Vector3(30f, 0f, 0f), s);
                Over(head, new Vector3(40f, -15f, 10f), s);
                Over(upperR, new Vector3(-20f, 0f, -70f), s);     // the fan arm drops to her side
                Over(lowerR, new Vector3(140f, 0f, 0f), s);
                Over(handR, new Vector3(30f, 0f, 0f), s);
                Over(upperL, new Vector3(0f, 0f, 10f), s);
                Over(skirt1, Vector3.zero, s); Over(skirt2, Vector3.zero, s); Over(skirt3, Vector3.zero, s);
            }
        }

        private static void Over(Transform b, Vector3 pose, float w) { if (b != null) b.localRotation = Quaternion.Slerp(b.localRotation, Quaternion.Euler(pose), w); }
    }
}
