using System.Collections.Generic;
using Photon.Pun;
using UnityEngine;
using UnityEngine.AI;

namespace Sedimented
{
    /// <summary>
    /// Red light, green light.
    /// Green: she roams, and hunts any player inside her range (the radius at which her music is audible).
    /// After a random while with someone in range she stops, the "shh" plays, and the lights around her go out.
    /// Red: she is frozen. Every player who was in range when the shh played is in the round: if their position
    /// moves, the "detected" sting plays and they die on the spot. Then the lights come back and she resumes.
    /// The host runs the state machine; each client watches its own player's movement and reports it.
    /// </summary>
    public class SedimentedAI : MonoBehaviour
    {
        public enum State { Spawn, Roam, Chase, Attack, Shh, Blackout, Resume, Stun, Despawn, Dead, Investigate, Leave }

        public Transform model;
        public AudioSource music;
        public AudioSource voice;
        public SedimentedIdle idle;

        private Enemy enemy;
        private PhotonView photonView;
        private EnemyHealth health;
        private State state = State.Spawn;
        private bool impulse = true;
        private float stateTimer;
        private float shhTimer;            // counts down while someone has been in range long enough
        private float inRangeFor;          // how long the nearest player has been inside the range
        private Vector3 destination;
        private PlayerAvatar target;
        private float lostTimer;
        private Vector3 lastSeen;              // where she last had line of sight to her target
        private bool searching;
        private float hitCooldown;
        private float musicFade;
        private readonly HashSet<int> roundPlayers = new HashSet<int>();   // view ids of players in the current round
        private readonly HashSet<int> killed = new HashSet<int>();
        private Vector3 lastPos;
        private float walkPhase;
        private Quaternion facing = Quaternion.identity;
        private Transform headBone;
        private float attackClock;
        private float unreachableFor;        // seconds she has seen her target but had no path to them
        private bool probing;                // this swipe is a check for someone hiding under something
        private float blackoutClock;         // host: seconds since the lights went out
        private Vector3 noiseAt;
        private float hurtFlash;
        private float syncTimer;
        private float quietFor;               // seconds since anyone was in range (for the teleport)
        private float teleportCooldown;
        private float lookAround;             // seconds left of the look-round she does when she gives up a chase (every client)
        private Quaternion lookBase;          // the way she faced when it started
        private int sentTargetId = -2;        // host: the target view id the clients were last told
        private float leaveFor;               // host: seconds spent walking away in Leave
        private Material[] skinMats;
        private bool hurtFlashWas;
        private PlayerAvatar caughtPlayer;      // whoever she detected, while the lock lasts
        private float caughtLockLeft;
        private bool facingSet;
        private const float AttackRange = 2.3f;

        private void Awake()
        {
            enemy = GetComponent<Enemy>();
            photonView = GetComponent<PhotonView>();
            health = GetComponent<EnemyHealth>();
            var spawn = GetComponent<EnemyStateSpawn>();
            if (spawn) spawn.OnSpawn.AddListener(OnSpawn);
            if (health) { health.onDeath.AddListener(OnDeath); health.onHurt.AddListener(OnHurt); }
            var vision = GetComponent<EnemyVision>();
            if (vision) vision.onVisionTriggered.AddListener(() => OnSeen(vision.onVisionTriggeredPlayer));
            var inv = GetComponent<EnemyStateInvestigate>();
            if (inv) inv.onInvestigateTriggered.AddListener(() => OnNoise(inv.onInvestigateTriggeredPosition));
            // touching her, bumping her with something you are carrying, or grabbing her gives you away
            if (enemy.Rigidbody)
            {
                EnemyRigidbody erb = enemy.Rigidbody;
                erb.onTouchPlayer.AddListener(() => OnTouched(erb.onTouchPlayerAvatar));
                erb.onTouchPlayerGrabbedObject.AddListener(() => OnTouched(erb.onTouchPlayerGrabbedObjectAvatar));
                erb.onGrabbed.AddListener(() => OnTouched(erb.onGrabbedPlayerAvatar));
            }
            if (model) foreach (Transform t in model.GetComponentsInChildren<Transform>(true)) if (t.name == "Head") headBone = t;
            if (headBone) enemy.KillLookAtTransform = headBone;
        }

        private void OnEnable()
        {
            if (!All.Contains(this)) All.Add(this);
            if (photonView) photonView.RefreshRpcMonoBehaviourCache();
            state = State.Spawn; impulse = true; stateTimer = 0f; target = null;
            shhTimer = Random.Range(Plugin.ShhMin.Value, Plugin.ShhMax.Value);
            Blackout.End(); // in case a previous copy of her left the lights off on this client
        }

        private void OnDisable() { All.Remove(this); if (music) music.Stop(); if (state == State.Blackout) Blackout.End(); }

        private void OnSpawn()
        {
            if (SemiFunc.IsMasterClientOrSingleplayer())
            {
                // the game's placement, as the Robe's own script did: a level point 18-35 m from the players that she fits in;
                // when there is none she is sent back and tries again in a few seconds
                if (!SemiFunc.EnemySpawn(enemy)) return;
                enemy.NavMeshAgent.Warp(enemy.Rigidbody.transform.position);
                target = null; state = State.Spawn; impulse = true; stateTimer = 0f;
            }
            StartCoroutine(SpawnDiagnostics());
        }
        /// <summary>Logs where the fan arm's bones and the renderer are shortly after spawn and again later, to catch parts that arrive late.</summary>
        private System.Collections.IEnumerator SpawnDiagnostics()
        {
            for (int i = 0; i < 3; i++)
            {
                yield return new WaitForSeconds(i == 0 ? 0.5f : 3f);
                if (!model) yield break;
                var smr = model.GetComponentInChildren<SkinnedMeshRenderer>();
                string bones = "";
                foreach (string n in new[] { "Hand_R", "Fan", "Hand_L", "Head" })
                    foreach (Transform t in model.GetComponentsInChildren<Transform>(true)) if (t.name == n) { bones += n + "=" + (t.position - model.position).ToString("0.00") + " "; break; }
                Texture2D atlas = Plugin.Atlas;
                string texState = atlas ? ("atlas " + atlas.width + " mips=" + atlas.mipmapCount + " loadedMip=" + atlas.loadedMipmapLevel + " desiredMip=" + atlas.desiredMipmapLevel + " streaming=" + atlas.streamingMipmaps) : "atlas DEAD";
                texState += " | streamingActive=" + QualitySettings.streamingMipmapsActive + " streamingCount=" + Texture.streamingTextureCount + " texMem=" + (Texture.currentTextureMemory / 1048576UL) + "/" + (Texture.totalTextureMemory / 1048576UL) + "MB";
                Plugin.Log.LogInfo("spawn+" + (0.5f + 3f * i) + "s: renderer " + (smr ? (smr.enabled ? "on" : "OFF") + " visible=" + smr.isVisible + " bounds=" + smr.bounds.size.ToString("0.0") + " mat=" + (smr.sharedMaterial ? smr.sharedMaterial.shader.name : "none") + " tex=" + (smr.sharedMaterial && smr.sharedMaterial.HasProperty("_BaseTexture") && smr.sharedMaterial.GetTexture("_BaseTexture") ? "ok" : "NONE") : "none")
                    + " scale=" + model.lossyScale.ToString("0.00") + " " + bones + "| " + texState);
            }
        }
        private void OnHurt()
        {
            hurtFlash = 1f;                                                            // every client: the emission flash
            if (voice && Sounds.Hurt) voice.PlayOneShot(Sounds.Hurt, Plugin.VoiceVolume.Value);
            if (CanBeWoken() && SemiFunc.IsMasterClientOrSingleplayer()) { target = Nearest(Plugin.Range.Value * 2f); if (target) Set(State.Chase); }
        }
        /// <summary>States she can be pulled into a chase from: roaming, checking a noise, or walking off to leave (unless the level is ending).</summary>
        private bool CanBeWoken()
        {
            if (state == State.Roam || state == State.Investigate || state == State.Leave) return true;
            return state == State.Despawn && enemy.EnemyParent && !enemy.EnemyParent.forceLeave;
        }
        private void OnTouched(PlayerAvatar p)
        {
            if (!SemiFunc.IsMasterClientOrSingleplayer() || !Alive(p)) return;
            if (CanBeWoken() || (state == State.Chase && target != p))
            {
                target = p; lastSeen = p.transform.position; searching = false; lostTimer = 0f;
                if (state != State.Chase) Set(State.Chase);
            }
        }

        private static readonly List<SedimentedAI> All = new List<SedimentedAI>();
        /// <summary>An item was used at a position, by a player (photon view id) or unknown (-1). Host only.</summary>
        internal static void ReportUse(Vector3 at, int playerViewId)
        {
            if (!SemiFunc.IsMasterClientOrSingleplayer()) return;
            PlayerAvatar user = null;
            if (playerViewId >= 0) foreach (PlayerAvatar p in SemiFunc.PlayerGetList()) if (p.photonView.ViewID == playerViewId) user = p;
            if (!user) user = SemiFunc.PlayerGetNearestPlayerAvatarWithinRange(2.5f, at);
            foreach (SedimentedAI s in All)
            {
                if (!s || !s.isActiveAndEnabled || s.state == State.Dead || s.state == State.Despawn) continue;
                // red light: using anything is the same as moving
                if (s.state == State.Blackout && s.blackoutClock > Plugin.SettleSeconds.Value && Alive(user) && s.roundPlayers.Contains(user.photonView.ViewID))
                {
                    s.Caught(user.photonView.ViewID); continue;
                }
                // outside a round her hearing is the game's own noise system (guns, explosions), like every other enemy
            }
        }

        private void OnNoise(Vector3 at)
        {
            if (!SemiFunc.IsMasterClientOrSingleplayer() || (state != State.Roam && state != State.Investigate)) return;
            noiseAt = at; if (state == State.Investigate) impulse = true; else Set(State.Investigate);
        }
        private void OnDeath()
        {
            if (state == State.Blackout) BlackoutEnd();
            Set(State.Dead);
            if (music) music.Stop();
            if (voice && Sounds.Death) voice.PlayOneShot(Sounds.Death, Plugin.VoiceVolume.Value);
            if (GameDirector.instance && enemy.CenterTransform)
            {
                GameDirector.instance.CameraShake.ShakeDistance(5f, 3f, 10f, enemy.CenterTransform.position, 0.5f);
                GameDirector.instance.CameraImpact.ShakeDistance(5f, 3f, 10f, enemy.CenterTransform.position, 0.05f);
            }
            if (SemiFunc.IsMasterClientOrSingleplayer()) enemy.EnemyParent.Despawn();   // the part the Robe's own script used to do
        }
        private void OnSeen(PlayerAvatar p)
        {
            if (!SemiFunc.IsMasterClientOrSingleplayer() || !Alive(p)) return;
            if (CanBeWoken() || (state == State.Chase && !target)) { target = p; lastSeen = p.transform.position; searching = false; lostTimer = 0f; Set(State.Chase); }
        }

        // ------------------------------------------------------------------ frame
        private void Update()
        {
            if (SemiFunc.IsMasterClientOrSingleplayer()) HostLogic();
            MusicLogic();
            WalkLogic();
            CaughtLockLogic();
        }

        private void HostLogic()
        {
            if (state == State.Dead) return;
            if (enemy.IsStunned() && state != State.Blackout) { Set(State.Stun); }
            else if (enemy.CurrentState == EnemyState.Despawn && state != State.Blackout && !target) { Set(State.Despawn); }

            // keep her around while she has someone to hunt
            if (target && state != State.Despawn)
            {
                EnemyParent ep = enemy.EnemyParent;
                if (ep.SpawnedTimer < 30f) ep.SpawnedTimer = 30f;
                if (enemy.CurrentState == EnemyState.Despawn && !ep.forceLeave) enemy.CurrentState = EnemyState.Roaming;
            }

            float range = Plugin.Range.Value;
            PlayerAvatar nearest = Nearest(range);
            // late joiners and dropped packets: restate her state every couple of seconds
            if (SemiFunc.IsMultiplayer() && (syncTimer -= Time.deltaTime) <= 0f) { syncTimer = 2f; photonView.RPC("Sedimented_StateRPC", RpcTarget.Others, (int)state); sentTargetId = -2; }
            int targetId = target ? target.photonView.ViewID : -1;
            if (SemiFunc.IsMultiplayer() && targetId != sentTargetId) { sentTargetId = targetId; photonView.RPC("Sedimented_TargetRPC", RpcTarget.Others, targetId); }
            // the Limbus habit: when nobody has been near her for a while she simply appears near someone, out of their sight
            quietFor = nearest ? 0f : quietFor + Time.deltaTime;
            teleportCooldown -= Time.deltaTime;
            if (Plugin.TeleportToPlayers.Value && state == State.Roam && quietFor > Plugin.TeleportAfter.Value && teleportCooldown <= 0f && TryTeleportNearSomeone())
            {
                teleportCooldown = 30f; quietFor = 0f; inRangeFor = 0f; impulse = true;
            }
            // caught on a step or a prop: snap the body back onto the agent
            if ((state == State.Roam || state == State.Chase || state == State.Investigate) && enemy.Rigidbody.notMovingTimer > 5f && enemy.NavMeshAgent.AgentVelocity.magnitude > 0.2f)
            {
                enemy.Rigidbody.Teleport(); enemy.Rigidbody.notMovingTimer = 0f;
                Plugin.Log.LogInfo("unstuck: body snapped back onto the path");
            }
            inRangeFor = nearest ? inRangeFor + Time.deltaTime : 0f;

            // her game runs while she roams or hunts, but only once someone in range can actually see her
            // (a 360-degree line of sight from her, no facing involved) and has been in range a few seconds
            bool visible = nearest && AnyoneSeesHer(range);
            if ((state == State.Roam || state == State.Chase || state == State.Attack) && inRangeFor >= Plugin.ShhGrace.Value && visible) shhTimer -= Time.deltaTime;
            if ((state == State.Roam || state == State.Chase) && shhTimer <= 0f && visible) { Set(State.Shh); return; }

            switch (state)
            {
                case State.Spawn:
                    if (Impulse()) stateTimer = 1.5f;
                    if (SemiFunc.EnemySpawnIdlePause()) break;                           // the level-start pause: every enemy holds still
                    if ((stateTimer -= Time.deltaTime) <= 0f) Set(SemiFunc.EnemyForceLeave(enemy) ? State.Leave : State.Roam);
                    break;

                case State.Roam:
                    if (lookAround > 0f) { enemy.NavMeshAgent.Stop(0.3f); impulse = true; break; }     // she looks round first
                    if (SemiFunc.EnemyForceLeave(enemy)) { Set(State.Leave); break; }
                    if (Impulse()) { stateTimer = 14f; if (!PickRoamPoint()) stateTimer = 2f; }
                    enemy.NavMeshAgent.OverrideAgent(Plugin.WalkSpeed.Value, enemy.NavMeshAgent.DefaultAcceleration, 0.2f);
                    if (destination != Vector3.zero) enemy.NavMeshAgent.SetDestination(destination);
                    if (enemy.Rigidbody.notMovingTimer > 1f) stateTimer -= Time.deltaTime * 3f;
                    if ((stateTimer -= Time.deltaTime) <= 0f || Vector3.Distance(transform.position, destination) < 1.5f) { impulse = true; }
                    break;

                case State.Chase:
                    // entering the chase only refreshes her knowledge if she can actually see you; otherwise she keeps the last real sighting
                    if (Impulse()) { lostTimer = 0f; searching = false; if (target && (lastSeen == Vector3.zero || CanSee(target))) lastSeen = target.transform.position; }
                    if (!Alive(target)) { target = null; Set(State.Roam); break; }
                    float dist = Vector3.Distance(transform.position, target.transform.position);
                    // regular sight: she tracks you while she can see you, walks to where she last saw you when she can't
                    if (CanSee(target))
                    {
                        lastSeen = target.transform.position; lostTimer = 0f; searching = false;
                        // in sight but nowhere she can walk to (on a shelf, across a gap): she loses interest like the others
                        unreachableFor = enemy.NavMeshAgent.CanReach(target.transform.position, 2.5f) ? 0f : unreachableFor + Time.deltaTime;
                        if (unreachableFor > 6f) { unreachableFor = 0f; target = null; Set(State.Roam); break; }
                    }
                    else
                    {
                        lostTimer += Time.deltaTime;
                        bool there = Vector3.Distance(transform.position, lastSeen) < 1.5f;
                        // someone tucked under furniture right here: swipe at the spot to check, like the base enemies do
                        if (there && (target.isCrouching || target.isCrawling) && dist < AttackRange + 0.4f && hitCooldown <= 0f)
                        {
                            probing = true; Set(State.Attack); break;
                        }
                        if (there && !searching) { searching = true; stateTimer = 4f; }
                        if (searching && (stateTimer -= Time.deltaTime) <= 0f) { GiveUp(); break; }
                        if (lostTimer > 12f) { GiveUp(); break; }
                        if (searching) { enemy.NavMeshAgent.Stop(0.3f); break; }
                        enemy.NavMeshAgent.OverrideAgent(Plugin.ChaseSpeed.Value, enemy.NavMeshAgent.DefaultAcceleration, 0.2f);
                        enemy.NavMeshAgent.SetDestination(lastSeen);
                        break;
                    }
                    hitCooldown -= Time.deltaTime;
                    if (dist < AttackRange)
                    {
                        // close enough: she holds her ground instead of walking into you, and attacks when she may
                        enemy.NavMeshAgent.Stop(0.3f);
                        if (hitCooldown <= 0f && Plugin.TouchDamage.Value > 0) { Set(State.Attack); break; }
                    }
                    else
                    {
                        enemy.NavMeshAgent.OverrideAgent(Plugin.ChaseSpeed.Value, enemy.NavMeshAgent.DefaultAcceleration, 0.2f);
                        enemy.NavMeshAgent.SetDestination(target.transform.position);
                    }
                    break;

                case State.Attack:
                    // she stops, winds up, and sweeps; the hit lands part-way through if you are still in reach
                    if (Impulse()) { stateTimer = SedimentedIdle.SwipeLength; hitCooldown = 2.2f; enemy.NavMeshAgent.Stop(SedimentedIdle.SwipeLength); }
                    enemy.NavMeshAgent.Stop(0.3f);
                    // the hit lands at the low point of the arc (0.7 s in), so it reaches a crouching player too
                    if (stateTimer > 0.6f && (stateTimer -= Time.deltaTime) <= 0.6f)
                    {
                        PlayerAvatar hit = null;
                        foreach (PlayerAvatar p in SemiFunc.PlayerGetList())
                            if (Alive(p) && Vector3.Distance(transform.position, p.transform.position) < AttackRange + 0.6f && (!hit || p == target)) hit = p;
                        if (hit)
                        {
                            hit.playerHealth.HurtOther(Plugin.TouchDamage.Value, transform.position, false, SemiFunc.EnemyGetIndex(enemy));
                            target = hit; lastSeen = hit.transform.position; searching = false; lostTimer = 0f;   // she felt the hit: she knows you're there
                        }
                        else if (probing) target = null;                                                           // nothing under there after all
                        probing = false;
                    }
                    else stateTimer -= Time.deltaTime;
                    if (stateTimer <= 0f) Set(Alive(target) ? State.Chase : State.Roam);
                    break;

                case State.Shh:
                    if (Impulse())
                    {
                        stateTimer = 0.6f;                 // the shh + a short flicker, then the lights die
                        enemy.NavMeshAgent.Stop(2f);
                        roundPlayers.Clear(); killed.Clear();
                        foreach (PlayerAvatar p in SemiFunc.PlayerGetList())
                            if (Alive(p) && Vector3.Distance(p.transform.position, transform.position) <= range) roundPlayers.Add(p.photonView.ViewID);
                        float duration = Random.Range(Plugin.BlackoutMin.Value, Plugin.BlackoutMax.Value);
                        int[] ids = new List<int>(roundPlayers).ToArray();
                        FreezeOthers(duration + stateTimer + 1.0f);          // the blackout stops every other enemy in range too
                        ShhRPC(transform.position, duration, ids);
                        if (SemiFunc.IsMultiplayer()) photonView.RPC("Sedimented_ShhRPC", RpcTarget.Others, transform.position, duration, ids);
                    }
                    enemy.NavMeshAgent.Stop(0.5f);
                    if ((stateTimer -= Time.deltaTime) <= 0f) Set(State.Blackout);
                    break;

                case State.Blackout:
                    if (Impulse()) { stateTimer = Blackout.Duration; blackoutClock = 0f; }
                    blackoutClock += Time.deltaTime;
                    enemy.NavMeshAgent.Stop(0.5f);
                    if ((stateTimer -= Time.deltaTime) <= 0f) { BlackoutEnd(); Set(State.Resume); }
                    break;

                case State.Resume:
                    if (Impulse()) { stateTimer = 1.0f; shhTimer = Random.Range(Plugin.ShhMin.Value, Plugin.ShhMax.Value); }
                    enemy.NavMeshAgent.Stop(0.3f);
                    if ((stateTimer -= Time.deltaTime) <= 0f) Set(target && lostTimer < 12f ? State.Chase : State.Roam);
                    break;

                case State.Stun:
                    if (Impulse() && voice && Sounds.Stun) voice.PlayOneShot(Sounds.Stun, Plugin.VoiceVolume.Value);
                    enemy.NavMeshAgent.Stop(0.3f);
                    if (!enemy.IsStunned()) Set(target ? State.Chase : State.Roam);
                    break;

                case State.Investigate:
                    // a noise: walk to it, look around for a moment, carry on
                    if (Impulse()) { stateTimer = 12f; if (NavMesh.SamplePosition(noiseAt, out NavMeshHit nh, 3f, -1)) destination = nh.position; else { Set(State.Roam); break; } }
                    if (SemiFunc.EnemyForceLeave(enemy)) { Set(State.Leave); break; }
                    enemy.NavMeshAgent.OverrideAgent(Plugin.ChaseSpeed.Value, enemy.NavMeshAgent.DefaultAcceleration, 0.2f);
                    enemy.NavMeshAgent.SetDestination(destination);
                    if (Vector3.Distance(transform.position, destination) < 1.6f) { enemy.NavMeshAgent.Stop(0.3f); stateTimer = Mathf.Min(stateTimer, 3f); }
                    if ((stateTimer -= Time.deltaTime) <= 0f) Set(State.Roam);
                    break;

                case State.Leave:
                    // the director's "spread out" (and the level's ending): walk to a point 30-50 m from the players, as the
                    // Robe does, then carry on roaming; being seen, touched or hit on the way pulls her straight back into a chase
                    if (Impulse())
                    {
                        stateTimer = 5f; leaveFor = 0f;
                        LevelPoint lp = SemiFunc.LevelPointGetPlayerDistance(transform.position, 30f, 50f);
                        if (!lp) lp = SemiFunc.LevelPointGetFurthestFromPlayer(transform.position, 5f);
                        if (!lp || !NavMesh.SamplePosition(lp.transform.position + Random.insideUnitSphere * 3f, out NavMeshHit lh, 5f, -1)) { Set(State.Roam); break; }
                        destination = lh.position; SemiFunc.EnemyLeaveStart(enemy);
                    }
                    leaveFor += Time.deltaTime;
                    enemy.NavMeshAgent.OverrideAgent(Plugin.WalkSpeed.Value, enemy.NavMeshAgent.DefaultAcceleration, 0.2f);
                    enemy.NavMeshAgent.SetDestination(destination);
                    if (enemy.Rigidbody.notMovingTimer > 2f) stateTimer -= Time.deltaTime;
                    if (Vector3.Distance(transform.position, destination) < 1f || stateTimer <= 0f || leaveFor > 45f) Set(State.Roam);
                    break;

                case State.Despawn:
                    // the game wants her gone (spawn timer out, stuck, or the level ending): she walks off as if roaming
                    // and vanishes once nobody can see her, like the Robe's own script did; she comes back later on her own
                    if (Impulse()) { stateTimer = 0f; if (!PickRoamPoint()) destination = transform.position; }
                    if (enemy.CurrentState != EnemyState.Despawn) { Set(State.Roam); break; }
                    stateTimer += Time.deltaTime;
                    if (stateTimer > 1.5f && (!AnyoneSeesHer(60f) || stateTimer > 25f)) { enemy.EnemyParent.Despawn(); break; }
                    enemy.NavMeshAgent.OverrideAgent(Plugin.WalkSpeed.Value, enemy.NavMeshAgent.DefaultAcceleration, 0.2f);
                    if (destination != Vector3.zero) enemy.NavMeshAgent.SetDestination(destination);
                    if (Vector3.Distance(transform.position, destination) < 1.5f && !PickRoamPoint()) destination = transform.position;
                    break;
            }
        }

        private void FreezeOthers(float seconds)
        {
            if (!Plugin.FreezeOthers.Value || !EnemyDirector.instance) return;
            float r = Plugin.Range.Value * Plugin.LightRadiusFactor.Value; int n = 0;
            foreach (EnemyParent ep in EnemyDirector.instance.enemiesSpawned)
            {
                if (!ep || !ep.Enemy || ep.Enemy == enemy || !ep.Spawned) continue;
                if (Vector3.Distance(ep.Enemy.transform.position, transform.position) > r) continue;
                ep.Enemy.Freeze(seconds); n++;
            }
            if (n > 0) Plugin.Log.LogInfo("blackout froze " + n + " other enemies");
        }

        private void BlackoutEnd()
        {
            LightsRPC();
            if (SemiFunc.IsMultiplayer()) photonView.RPC("Sedimented_LightsRPC", RpcTarget.Others);
        }
        private void LightsRPC()
        {
            Blackout.End();
            if (voice && Sounds.Clap) { voice.transform.localPosition = new Vector3(0f, 1.6f, 0f); voice.PlayOneShot(Sounds.Clap, Plugin.VoiceVolume.Value); }   // her clap: green light
        }

        // ------------------------------------------------------------------ local presentation (every client)
        private Vector3 LookPoint() { return headBone ? headBone.position : transform.position + Vector3.up * 2.3f; }

        /// <summary>The Ceiling Eye's hold: soft aim, zoom and vignette for the caught player, eyes locked on her for everyone.</summary>
        private void CaughtLockLogic()
        {
            if (!caughtPlayer) return;
            caughtLockLeft -= Time.deltaTime;
            if (caughtLockLeft <= 0f || caughtPlayer.deadSet) { if (caughtPlayer.isLocal) Blackout.CaughtOver(); caughtPlayer = null; return; }
            Vector3 look = LookPoint();
            SemiFunc.PlayerEyesOverride(caughtPlayer, look, 0.1f, gameObject);
            caughtPlayer.OverridePupilSize(2f, 5, 5f, 0.5f, 5f, 0.5f);
            if (!caughtPlayer.isLocal) return;
            if (CameraAim.Instance) CameraAim.Instance.AimTargetSoftSet(look, 0.2f, 3f, 15f, gameObject, 100);
            if (PostProcessing.Instance) PostProcessing.Instance.VignetteOverride(new Color(0.8f, 0f, 0f), 0.6f, 1f, 20f, 2f, 0.5f, gameObject);
            if (PostProcessing.Instance) PostProcessing.Instance.SaturationOverride(-30f, 20f, 2f, 0.5f, gameObject);
            if (CameraZoom.Instance) CameraZoom.Instance.OverrideZoomSet(40f, 0.2f, 1.5f, 1.5f, gameObject, 50);
        }

        private void MusicLogic()
        {
            if (!music) return;
            bool hunting = state == State.Roam || state == State.Chase || state == State.Attack || state == State.Resume || state == State.Leave;
            float want = hunting ? Plugin.MusicVolume.Value * 0.8f : 0f;          // a touch under the configured level
            bool cut = state == State.Shh || state == State.Blackout;             // red light: dead silence
            musicFade = cut ? 0f : Mathf.MoveTowards(musicFade, want, Time.deltaTime * 0.8f);
            if (musicFade > 0.001f)
            {
                if (!music.isPlaying && Sounds.Music) { music.clip = Sounds.Music; music.Play(); }
                music.volume = musicFade;
            }
            else if (music.isPlaying) music.Stop();
        }

        private void LateUpdate()
        {
            if (!model || !enemy || !enemy.Rigidbody) return;
            // face the way she moves (or her target when she stands and attacks), ignoring the physics body's yaw
            Vector3 fwd = Vector3.zero; float turnSpeed = 5f;
            if (caughtPlayer) { fwd = caughtPlayer.transform.position - transform.position; turnSpeed = 14f; }   // she snaps round to whoever she caught
            else if ((state == State.Attack || state == State.Shh || state == State.Blackout || (state == State.Chase && enemy.NavMeshAgent.AgentVelocity.magnitude < 0.3f)) && target) fwd = target.transform.position - transform.position;
            else if (lookAround > 0f)
            {
                // she lost you: a slow look to one side, then the other, before she wanders off
                lookAround -= Time.deltaTime;
                float a = Mathf.Sin((LookRoundTime - lookAround) * 2.4f) * 65f;
                fwd = Quaternion.Euler(0f, a, 0f) * (lookBase * Vector3.forward); turnSpeed = 4f;
            }
            else if (enemy.NavMeshAgent != null && enemy.NavMeshAgent.AgentVelocity.magnitude > 0.15f) fwd = enemy.NavMeshAgent.AgentVelocity;
            fwd.y = 0f;
            if (fwd.sqrMagnitude > 0.01f) { Quaternion want = Quaternion.LookRotation(fwd); facing = facingSet ? Quaternion.Slerp(facing, want, Time.deltaTime * turnSpeed) : want; facingSet = true; }
            if (facingSet) model.rotation = facing;
            // keep her feet on the floor whatever height the physics capsule rides at
            // the body may be knocked about while stunned: keep the model upright and on the floor regardless
            Transform body = enemy.Rigidbody.transform;
            model.position = body.position + new Vector3(0f, -Plugin.BodyHeight / 2f, 0f);
            Vector3 from = body.position + Vector3.up * 0.5f;
            if (Physics.Raycast(from, Vector3.down, out RaycastHit hit, 4f, LayerMask.GetMask("Default")))
            {
                Vector3 p = model.position; p.y = Mathf.Max(hit.point.y + 0.01f, Mathf.Lerp(p.y, hit.point.y + 0.01f, 0.5f)); model.position = p;
            }
            else if (NavMesh.SamplePosition(body.position, out NavMeshHit nav, 3f, -1))
            {
                Vector3 p = model.position; p.y = nav.position.y; model.position = p;
            }
        }

        private void WalkLogic()
        {
            if (!idle) return;
            Vector3 p = transform.position;
            float speed = (p - lastPos).magnitude / Mathf.Max(Time.deltaTime, 1e-4f);
            lastPos = p;
            idle.frozen = state == State.Shh || state == State.Blackout || state == State.Dead;
            idle.stunned = state == State.Stun || (enemy && enemy.IsStunned());
            if (enemy && enemy.Rigidbody && enemy.Rigidbody.rb)
            {
                Rigidbody rb = enemy.Rigidbody.rb;
                if ((rb.constraints & RigidbodyConstraints.FreezeRotationX) == 0) rb.constraints |= RigidbodyConstraints.FreezeRotationX | RigidbodyConstraints.FreezeRotationZ;
                if (Mathf.Abs(rb.transform.eulerAngles.x) > 1f || Mathf.Abs(rb.transform.eulerAngles.z) > 1f)
                    rb.transform.rotation = Quaternion.Euler(0f, rb.transform.eulerAngles.y, 0f);
            }
            // hurt: a quick emission flash on every client (her shader has no colour overlay)
            if (skinMats == null && model) { var r = model.GetComponentInChildren<SkinnedMeshRenderer>(); if (r) skinMats = r.materials; }
            if (skinMats != null && (hurtFlash > 0f || hurtFlashWas))
            {
                hurtFlash = Mathf.Max(0f, hurtFlash - Time.deltaTime * 4f);
                Color c = new Color(0.9f, 0.1f, 0.1f) * (hurtFlash * 0.9f);
                foreach (Material m in skinMats) if (m && m.HasProperty("_EmissionColor")) m.SetColor("_EmissionColor", c);
                hurtFlashWas = hurtFlash > 0f;
            }
            attackClock = state == State.Attack ? attackClock + Time.deltaTime : 0f;
            idle.attackTime = state == State.Attack ? attackClock : -1f;
            idle.walk = Mathf.Clamp01(speed / 2.5f);
        }

        // ------------------------------------------------------------------ helpers
        private bool Impulse() { if (!impulse) return false; impulse = false; return true; }
        private const float LookRoundTime = 2.6f;
        private void GiveUp()
        {
            target = null; Set(State.Roam);
            LookRPC();
            if (SemiFunc.IsMultiplayer()) photonView.RPC("Sedimented_LookRPC", RpcTarget.Others);
        }
        private void LookRPC() { lookAround = LookRoundTime; lookBase = facingSet ? facing : model.rotation; }
        private static bool Alive(PlayerAvatar p) { return p && !p.deadSet && !p.isDisabled; }

        private PlayerAvatar Nearest(float range)
        {
            PlayerAvatar best = null; float bestD = range;
            foreach (PlayerAvatar p in SemiFunc.PlayerGetList())
            {
                if (!Alive(p)) continue;
                float d = Vector3.Distance(p.transform.position, transform.position);
                if (d < bestD) { bestD = d; best = p; }
            }
            return best;
        }

        /// <summary>Picks a level point 10-16 m from a living player that the player cannot see, and moves her there.</summary>
        private bool TryTeleportNearSomeone()
        {
            List<PlayerAvatar> players = new List<PlayerAvatar>();
            foreach (PlayerAvatar p in SemiFunc.PlayerGetList()) if (Alive(p)) players.Add(p);
            if (players.Count == 0) return false;
            PlayerAvatar who = players[Random.Range(0, players.Count)];
            for (int attempt = 0; attempt < 12; attempt++)
            {
                LevelPoint lp = SemiFunc.LevelPointGet(who.transform.position, 10f, 16f);
                if (!lp) break;
                Vector3 at = lp.transform.position;
                if (!NavMesh.SamplePosition(at, out NavMeshHit hit, 2f, -1)) continue;
                at = hit.position;
                // must be hidden from everyone
                bool seen = false;
                foreach (PlayerAvatar p in players)
                    if (SeesFrom(at + Vector3.up * 2.3f, p, 60f, enemy.VisionMask)) { seen = true; break; }
                if (seen) continue;
                enemy.EnemyTeleported(at);
                if (voice && Sounds.Teleport) voice.PlayOneShot(Sounds.Teleport, Plugin.VoiceVolume.Value);
                Plugin.Log.LogInfo("teleported near " + who.name);
                return true;
            }
            return false;
        }

        private bool AnyoneSeesHer(float range)
        {
            foreach (PlayerAvatar p in SemiFunc.PlayerGetList())
                if (Alive(p) && Vector3.Distance(p.transform.position, transform.position) <= range && CanSee(p)) return true;
            return false;
        }

        private static readonly RaycastHit[] sightHits = new RaycastHit[32];
        /// <summary>The game's own rule: cast through the vision mask and accept if the nearest thing that is not an enemy is the player.</summary>
        internal static bool SeesFrom(Vector3 eye, PlayerAvatar p, float maxDistance, LayerMask mask)
        {
            if (!p) return false;
            Vector3 to = (p.PlayerVisionTarget && p.PlayerVisionTarget.VisionTransform) ? p.PlayerVisionTarget.VisionTransform.position : p.transform.position + Vector3.up * 1.2f;
            Vector3 dir = to - eye; float dist = dir.magnitude;
            if (dist > maxDistance || dist < 0.01f) return false;
            int n = Physics.RaycastNonAlloc(eye, dir / dist, sightHits, dist + 0.05f, mask, QueryTriggerInteraction.Ignore);
            float nearest = float.MaxValue; bool nearestIsPlayer = true;
            for (int i = 0; i < n; i++)
            {
                Transform t = sightHits[i].transform;
                if (!t || t.CompareTag("Enemy") || t.GetComponentInParent<EnemyRigidbody>()) continue;
                bool isPlayer = t.CompareTag("Player") || t.GetComponentInParent<PlayerAvatar>() == p || t.GetComponentInParent<PlayerTumble>();
                if (sightHits[i].distance < nearest) { nearest = sightHits[i].distance; nearestIsPlayer = isPlayer; }
            }
            return nearestIsPlayer;
        }

        private bool CanSee(PlayerAvatar p)
        {
            Vector3 eye = headBone ? headBone.position : transform.position + Vector3.up * 2.3f;
            return SeesFrom(eye, p, Plugin.Range.Value * 1.6f, enemy.VisionMask);
        }

        private bool PickRoamPoint()
        {
            LevelPoint lp = SemiFunc.LevelPointGet(transform.position, 5f, 20f) ?? SemiFunc.LevelPointGet(transform.position, 0f, 999f);
            if (lp && NavMesh.SamplePosition(lp.transform.position + Random.insideUnitSphere * 2f, out NavMeshHit hit, 5f, -1)) { destination = hit.position; return true; }
            destination = Vector3.zero; return false;
        }

        private void Set(State s)
        {
            if (!SemiFunc.IsMasterClientOrSingleplayer() || s == state) return;
            state = s; impulse = true; stateTimer = 0f;
            if (SemiFunc.IsMultiplayer()) photonView.RPC("Sedimented_StateRPC", RpcTarget.Others, (int)s);
        }

        /// <summary>Called by the local blackout watcher when this client's player moved during a round.</summary>
        internal void ReportMoved()
        {
            int id = PlayerAvatar.instance.photonView.ViewID;
            if (SemiFunc.IsMasterClientOrSingleplayer()) Caught(id);
            else photonView.RPC("Sedimented_MovedRPC", RpcTarget.MasterClient, id);
        }

        private void Caught(int viewId)
        {
            if (state != State.Blackout && state != State.Shh) return;
            if (!roundPlayers.Contains(viewId) || killed.Contains(viewId)) return;
            killed.Add(viewId);
            PlayerAvatar victim = null;
            foreach (PlayerAvatar p in SemiFunc.PlayerGetList()) if (p.photonView.ViewID == viewId) victim = p;
            if (!Alive(victim)) return;
            Vector3 pos = victim.transform.position;
            DetectedRPC(pos, viewId);
            if (SemiFunc.IsMultiplayer()) photonView.RPC("Sedimented_DetectedRPC", RpcTarget.Others, pos, viewId);
            StartCoroutine(KillAfter(victim, pos, Plugin.DetectedDelay.Value));   // let the "detected" sting be heard before the death
            Plugin.Log.LogInfo("caught " + victim.name + " moving during the blackout");
        }

        private System.Collections.IEnumerator KillAfter(PlayerAvatar victim, Vector3 pos, float delay)
        {
            yield return new WaitForSeconds(delay);
            if (Alive(victim)) victim.playerHealth.HurtOther(Plugin.InstantKill.Value ? 9999 : Plugin.CaughtDamage.Value, pos, false, SemiFunc.EnemyGetIndex(enemy));
        }

        // ------------------------------------------------------------------ RPCs
        [PunRPC]
        public void Sedimented_StateRPC(int s, PhotonMessageInfo info = default)
        {
            if (SemiFunc.MasterOnlyRPC(info)) { state = (State)s; impulse = true; }
        }

        [PunRPC]
        public void Sedimented_ShhRPC(Vector3 at, float duration, int[] players, PhotonMessageInfo info = default)
        {
            if (SemiFunc.MasterOnlyRPC(info)) ShhRPC(at, duration, players);
        }
        private void ShhRPC(Vector3 at, float duration, int[] players)
        {
            if (voice && Sounds.Shh) { voice.transform.localPosition = new Vector3(0f, 1.6f, 0f); voice.PlayOneShot(Sounds.Shh, Plugin.VoiceVolume.Value); }
            bool me = PlayerAvatar.instance && System.Array.IndexOf(players, PlayerAvatar.instance.photonView.ViewID) >= 0;
            Blackout.Begin(this, at, duration, me);
        }

        [PunRPC]
        public void Sedimented_LightsRPC(PhotonMessageInfo info = default) { if (SemiFunc.MasterOnlyRPC(info)) LightsRPC(); }

        [PunRPC]
        public void Sedimented_LookRPC(PhotonMessageInfo info = default) { if (SemiFunc.MasterOnlyRPC(info)) LookRPC(); }

        [PunRPC]
        public void Sedimented_TargetRPC(int id, PhotonMessageInfo info = default)
        {
            if (!SemiFunc.MasterOnlyRPC(info)) return;
            target = null;
            foreach (PlayerAvatar p in SemiFunc.PlayerGetList()) if (p.photonView.ViewID == id) target = p;
        }

        [PunRPC]
        public void Sedimented_MovedRPC(int viewId, PhotonMessageInfo info = default)
        {
            if (SemiFunc.IsMasterClientOrSingleplayer()) Caught(viewId);
        }

        [PunRPC]
        public void Sedimented_DetectedRPC(Vector3 at, int victimId, PhotonMessageInfo info = default)
        {
            if (SemiFunc.MasterOnlyRPC(info)) DetectedRPC(at, victimId);
        }
        private void DetectedRPC(Vector3 at, int victimId)
        {
            if (voice && Sounds.Detected) { voice.transform.position = at + Vector3.up * 1.2f; voice.PlayOneShot(Sounds.Detected, Plugin.VoiceVolume.Value); }
            Blackout.Flash(PlayerAvatar.instance && PlayerAvatar.instance.photonView.ViewID == victimId);
            // the caught player is turned to face her for their last moment, and the death camera keeps looking at her
            foreach (PlayerAvatar p in SemiFunc.PlayerGetList())
            {
                if (p.photonView.ViewID != victimId) continue;
                caughtPlayer = p; caughtLockLeft = Plugin.DetectedDelay.Value + 1.0f;    // the lock lasts while you are alive and she holds your gaze
                if (p.isLocal && CameraAim.Instance)
                {
                    if (p.physGrabber) p.physGrabber.ReleaseObject(-1, 0.5f);
                    CameraAim.Instance.AimTargetSet(LookPoint(), 0.4f, 3f, gameObject, 100);   // the Ceiling Eye's snap, half again as fast
                    if (CameraGlitch.Instance) CameraGlitch.Instance.PlayLongHurt(false);     // the red hurt filter you get when you die
                }
            }
        }
    }
}
