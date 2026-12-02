using System.Collections;
using System.IO;
using UnityEngine;
using UnityEngine.Networking;

namespace Sedimented
{
    /// <summary>Loads the mod's ogg clips from the plugin folder's sounds/ directory.</summary>
    internal static class Sounds
    {
        public static AudioClip Music;      // "Please Follow Nobody", loops while she hunts
        public static AudioClip Shh;        // the warning: lights are about to go out
        public static AudioClip Detected;   // someone moved
        public static AudioClip Clap;       // her clap as the lights come back: green light
        // optional: she is voiceless in Limbus, so these stay silent unless a clip is dropped into sounds/
        public static AudioClip Stun;       // stun.ogg
        public static AudioClip Hurt;       // hurt.ogg
        public static AudioClip Death;      // death.ogg
        public static AudioClip Teleport;   // teleport.ogg
        public static bool Done;

        public static IEnumerator LoadAll(string folder)
        {
            yield return Load(Path.Combine(folder, "sounds", "shh.ogg"), c => Shh = c);
            yield return Load(Path.Combine(folder, "sounds", "detected.ogg"), c => Detected = c);
            yield return Load(Path.Combine(folder, "sounds", "clap.ogg"), c => Clap = c);
            yield return Load(Path.Combine(folder, "sounds", "follow_nobody.ogg"), c => Music = c, compressed: true);
            yield return Load(Path.Combine(folder, "sounds", "stun.ogg"), c => Stun = c, optional: true);
            yield return Load(Path.Combine(folder, "sounds", "hurt.ogg"), c => Hurt = c, optional: true);
            yield return Load(Path.Combine(folder, "sounds", "death.ogg"), c => Death = c, optional: true);
            yield return Load(Path.Combine(folder, "sounds", "teleport.ogg"), c => Teleport = c, optional: true);
            Done = true;
            Plugin.Log.LogInfo("sounds loaded: music " + (Music != null ? Music.length.ToString("0") + " s" : "MISSING") + ", shh " + (Shh != null) + ", detected " + (Detected != null));
        }

        private static IEnumerator Load(string path, System.Action<AudioClip> set, bool compressed = false, bool optional = false)
        {
            if (!File.Exists(path)) { if (!optional) Plugin.Log.LogError("sound missing: " + path); yield break; }
            string url = "file:///" + path.Replace("\\", "/");
            using (UnityWebRequest req = UnityWebRequestMultimedia.GetAudioClip(url, AudioType.OGGVORBIS))
            {
                ((DownloadHandlerAudioClip)req.downloadHandler).compressed = compressed;   // long music: keep the ogg, decode on play
                ((DownloadHandlerAudioClip)req.downloadHandler).streamAudio = false;
                yield return req.SendWebRequest();
                if (req.result != UnityWebRequest.Result.Success) { Plugin.Log.LogError("failed to load " + path + ": " + req.error); yield break; }
                AudioClip clip = null;
                try { clip = DownloadHandlerAudioClip.GetContent(req); } catch (System.Exception e) { Plugin.Log.LogError("could not decode " + path + ": " + e.Message); }
                if (clip == null) { Plugin.Log.LogError("no clip from " + path); yield break; }
                clip.name = Path.GetFileNameWithoutExtension(path);
                set(clip);
            }
        }
    }
}
