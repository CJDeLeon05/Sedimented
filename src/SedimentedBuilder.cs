using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using HarmonyLib;
using REPOLib.Modules;
using REPOLib.Objects.Sdk;
using UnityEngine;
using UnityEngine.Audio;
using UnityEngine.Events;

namespace Sedimented
{
    /// <summary>
    /// Builds "Enemy - Sedimented" by cloning the game's Robe enemy (which supplies the Enemy / EnemyParent /
    /// NavMeshAgent / Rigidbody / Health / Vision plumbing and the Photon view), stripping the Robe's own AI,
    /// swapping in the Sedimented model from the asset bundle, and adding <see cref="SedimentedAI"/>.
    /// Registered through REPOLib so she spawns like any other enemy.
    /// </summary>
    internal static class SedimentedBuilder
    {
        public const string PrefabName = "Enemy - Sedimented";
        public static EnemySetup Setup;
        public static GameObject Prefab;
        private static bool tried;

        public static void BuildAndRegister(EnemyDirector director)
        {
            if (tried) return;
            tried = true;
            if (Plugin.ModelPrefab == null) throw new Exception("the Sedimented model bundle did not load");

            EnemySetup robe = director.enemiesDifficulty1.Concat(director.enemiesDifficulty2).Concat(director.enemiesDifficulty3)
                .FirstOrDefault(s => s && s.name.Contains("Robe"));
            if (robe == null) throw new Exception("could not find the Robe enemy to build on");
            GameObject robePrefab = robe.spawnObjects.Select(r => r?.Prefab).FirstOrDefault(p => p && p.GetComponent<EnemyParent>());
            if (robePrefab == null) throw new Exception("the Robe enemy has no prefab");

            var holder = new GameObject("Sedimented Prefabs");
            holder.SetActive(false);
            holder.hideFlags = HideFlags.HideAndDontSave;
            UnityEngine.Object.DontDestroyOnLoad(holder);

            GameObject go = UnityEngine.Object.Instantiate(robePrefab, holder.transform);
            go.name = PrefabName;
            EnemyParent parent = go.GetComponent<EnemyParent>();
            Enemy enemy = go.GetComponentInChildren<Enemy>(true);
            EnemyRigidbody erb = go.GetComponentInChildren<EnemyRigidbody>(true);
            if (!enemy || !erb) throw new Exception("the Robe prefab is missing Enemy or EnemyRigidbody");

            AudioMixerGroup mixer = go.GetComponentsInChildren<AudioSource>(true).Select(a => a.outputAudioMixerGroup).FirstOrDefault(g => g);

            // strip the Robe's own behaviour and visuals
            foreach (MonoBehaviour mb in go.GetComponentsInChildren<MonoBehaviour>(true))
                if (mb && mb.GetType().Name.StartsWith("EnemyRobe")) UnityEngine.Object.DestroyImmediate(mb);
            foreach (Animator a in go.GetComponentsInChildren<Animator>(true)) a.enabled = false;
            foreach (Renderer r in go.GetComponentsInChildren<Renderer>(true)) r.enabled = false;
            foreach (Light l in go.GetComponentsInChildren<Light>(true)) l.enabled = false;
            foreach (AudioSource a in go.GetComponentsInChildren<AudioSource>(true)) a.playOnAwake = false;

            // detach the Robe's event wiring (it pointed at the scripts we just removed)
            var spawn = enemy.GetComponent<EnemyStateSpawn>(); if (spawn) spawn.OnSpawn = new UnityEvent();
            var vision = enemy.GetComponent<EnemyVision>(); if (vision) { vision.onVisionTriggered = new UnityEvent(); vision.VisionDistance = Plugin.Range.Value; }
            var investigate = enemy.GetComponent<EnemyStateInvestigate>(); if (investigate) investigate.onInvestigateTriggered = new UnityEvent();
            var health = enemy.GetComponent<EnemyHealth>();
            if (health)
            {
                health.onHurt = new UnityEvent(); health.onDeathStart = new UnityEvent(); health.onDeath = new UnityEvent(); health.onObjectHurt = new UnityEvent();
                health.health = Plugin.Health.Value;
                health.impactHurt = true;
                if (health.impactLightDamage <= 0) health.impactLightDamage = 5;
                if (health.impactMediumDamage <= 0) health.impactMediumDamage = 15;
                if (health.impactHeavyDamage <= 0) health.impactHeavyDamage = 40;
            }
            foreach (FieldInfo f in typeof(EnemyRigidbody).GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic))
                if (f.FieldType == typeof(UnityEvent)) f.SetValue(erb, new UnityEvent());

            // the model
            GameObject model = UnityEngine.Object.Instantiate(Plugin.ModelPrefab, erb.transform);
            model.name = "Sedimented Model";
            model.transform.localPosition = new Vector3(0f, -Plugin.BodyHeight / 2f, 0f);
            model.transform.localRotation = Quaternion.identity;
            Plugin.ApplyGameLook(model);
            foreach (Renderer r in model.GetComponentsInChildren<Renderer>(true)) r.enabled = true;
            if (health) health.meshParent = model.transform;

            RebuildBody(erb, model);

            AudioSource music = NewSource(model.transform, "Sedimented Music", mixer, true, Plugin.Range.Value);
            AudioSource voice = NewSource(model.transform, "Sedimented Voice", mixer, false, Plugin.Range.Value * 2f);

            SedimentedAI ai = enemy.gameObject.AddComponent<SedimentedAI>();
            ai.model = model.transform; ai.music = music; ai.voice = voice;
            SedimentedIdle idle = model.AddComponent<SedimentedIdle>();
            ai.idle = idle;

            parent.enemyName = "Sedimented";
            parent.enemyNameLocalized = null;
            parent.difficulty = (EnemyParent.Difficulty)(Mathf.Clamp(Plugin.Difficulty.Value, 1, 3) - 1);
            parent.SpawnedTimeMin = 240f; parent.SpawnedTimeMax = 400f;
            parent.DespawnedTimeMin = 60f; parent.DespawnedTimeMax = 150f;

            Setup = UnityEngine.Object.Instantiate(robe);
            Setup.name = PrefabName;
            var rarity = ScriptableObject.CreateInstance<RarityPreset>();
            rarity.name = "Rarity - Sedimented"; rarity.chance = Plugin.Rarity.Value;
            Setup.rarityPreset = rarity;
            UnityEngine.Object.DontDestroyOnLoad(Setup); UnityEngine.Object.DontDestroyOnLoad(rarity);
            var content = ScriptableObject.CreateInstance<EnemyContent>();
            AccessTools.Field(typeof(EnemyContent), "_setup").SetValue(content, Setup);
            AccessTools.Field(typeof(EnemyContent), "_spawnObjects").SetValue(content, new List<GameObject> { go });
            Enemies.RegisterEnemy(content);
            Prefab = go;
            Plugin.Log.LogInfo("registered " + PrefabName + " (tier " + Plugin.Difficulty.Value + ", health " + Plugin.Health.Value + ")");
        }

        /// <summary>Replace the Robe's body colliders with one capsule the size of her torso.</summary>
        private static void RebuildBody(EnemyRigidbody erb, GameObject model)
        {
            Transform t = erb.transform;
            int layer = -1; PhysicsMaterial mat = null;
            foreach (Collider c in t.GetComponentsInChildren<Collider>(true))
            {
                if (c.transform.IsChildOf(model.transform)) continue;
                if (c.isTrigger || c == erb.playerCollision || !c.CompareTag("Phys Grab Object")) continue;
                if (layer < 0) { layer = c.gameObject.layer; mat = c.sharedMaterial; }
                GameObject host = c.gameObject;
                UnityEngine.Object.DestroyImmediate(c);
                if (!host.GetComponent<Collider>()) { var pgc = host.GetComponent<PhysGrabObjectCollider>(); if (pgc) UnityEngine.Object.DestroyImmediate(pgc); }
            }
            if (layer < 0) layer = LayerMask.NameToLayer("PhysGrabObject");
            var body = new GameObject("Sedimented Body Collider") { layer = layer, tag = "Phys Grab Object" };
            body.transform.SetParent(t, false);
            var cap = body.AddComponent<CapsuleCollider>();
            // the rigidbody rides erb.localPosition.y above the agent's floor point; put the capsule's bottom there plus a little clearance
            float floorBelow = Mathf.Max(0.3f, erb.transform.localPosition.y);
            // the body is held at height by the agent follow, so the capsule can float a step's height above the floor:
            // stairs and small props pass under it instead of catching its bottom edge
            const float StepClearance = 0.32f;
            cap.direction = 1; cap.radius = 0.42f; cap.height = Plugin.BodyHeight - StepClearance; cap.center = new Vector3(0f, (Plugin.BodyHeight - StepClearance) / 2f - floorBelow + StepClearance, 0f); cap.sharedMaterial = mat;
            Plugin.Log.LogInfo("body capsule: rigidbody sits " + floorBelow.ToString("0.00") + " m above the floor, capsule bottom at " + (cap.center.y - Plugin.BodyHeight / 2f).ToString("0.00"));
            body.AddComponent<PhysGrabObjectCollider>();
            erb.gravity = true; erb.stunFromFall = false; erb.grabStun = true;
            var rb = t.GetComponent<Rigidbody>();
            if (rb)
            {
                rb.centerOfMass = new Vector3(0f, -Plugin.BodyHeight * 0.3f, 0f);      // heavy skirt: bottom-heavy
                rb.constraints = RigidbodyConstraints.FreezeRotationX | RigidbodyConstraints.FreezeRotationZ;   // she never tips over, even stunned
            }
        }

        private static AudioSource NewSource(Transform parent, string name, AudioMixerGroup mixer, bool loop, float maxDistance)
        {
            var go = new GameObject(name);
            go.transform.SetParent(parent, false);
            go.transform.localPosition = new Vector3(0f, 1.6f, 0f);
            var a = go.AddComponent<AudioSource>();
            a.outputAudioMixerGroup = mixer; a.loop = loop; a.playOnAwake = false;
            a.spatialBlend = 1f; a.rolloffMode = AudioRolloffMode.Linear; a.minDistance = 3f; a.maxDistance = maxDistance; a.dopplerLevel = 0f;
            return a;
        }
    }
}
