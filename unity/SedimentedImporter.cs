// Turns the Python-generated model (sedimented_model.json + sedimented_atlas.png) into a skinned
// prefab, builds the "sedimented" asset bundle for Windows and renders preview images.
//
//   Unity.exe -batchmode -projectPath <proj> -executeMethod SedimentedImporter.BuildAll -quit
//             -modelDir "<folder with sedimented_model.json>"
using System;
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEngine;

public static class SedimentedImporter
{
    [Serializable] public class JBone { public string name; public int parent; public float[] pos; }
    [Serializable] public class JModel { public float height; public JBone[] bones; public float[] v; public float[] n; public float[] uv; public int[] tri; public int[] bi; public float[] bw; }

    const string AssetDir = "Assets/Sedimented";
    const string BundleName = "sedimented";

    static string Arg(string name, string fallback)
    {
        string[] args = Environment.GetCommandLineArgs();
        for (int i = 0; i < args.Length - 1; i++) if (args[i] == name) return args[i + 1];
        return fallback;
    }

    public static void BuildAll()
    {
        string modelDir = Arg("-modelDir", @"C:\Users\chris\AppData\Roaming\r2modmanPlus-local\REPO\profiles\tv test\Sedimented\model");
        string variant = Arg("-modelVariant", "");            // "" = the generator's model, "v2" = the Blender-stage model
        string suffix = variant == "" ? "" : "_" + variant;
        string json = File.ReadAllText(Path.Combine(modelDir, "sedimented_model" + suffix + ".json"));
        JModel m = JsonUtility.FromJson<JModel>(json);
        Debug.Log($"[Sedimented] model: {m.v.Length / 3} verts, {m.tri.Length / 3} tris, {m.bones.Length} bones");

        Directory.CreateDirectory(AssetDir);

        // ---- texture
        string texPath = AssetDir + "/sedimented_atlas.png";
        File.Copy(Path.Combine(modelDir, "sedimented_atlas" + suffix + ".png"), texPath, true);
        AssetDatabase.ImportAsset(texPath, ImportAssetOptions.ForceUpdate);
        var ti = (TextureImporter)AssetImporter.GetAtPath(texPath);
        ti.maxTextureSize = 4096; ti.mipmapEnabled = true; ti.streamingMipmaps = false; ti.sRGBTexture = true; ti.textureCompression = TextureImporterCompression.CompressedHQ;
        ti.wrapMode = TextureWrapMode.Clamp; ti.filterMode = FilterMode.Bilinear;
        ti.SaveAndReimport();
        var tex = AssetDatabase.LoadAssetAtPath<Texture2D>(texPath);
        Texture2D normalTex = null;
        string normalSrc = Path.Combine(modelDir, "normal" + suffix + ".png");
        if (File.Exists(normalSrc))
        {
            string normalPath = AssetDir + "/sedimented_normal.png";
            File.Copy(normalSrc, normalPath, true);
            AssetDatabase.ImportAsset(normalPath, ImportAssetOptions.ForceUpdate);
            var ni = (TextureImporter)AssetImporter.GetAtPath(normalPath);
            ni.textureType = TextureImporterType.NormalMap; ni.maxTextureSize = 4096; ni.mipmapEnabled = true; ni.streamingMipmaps = false;
            ni.SaveAndReimport();
            normalTex = AssetDatabase.LoadAssetAtPath<Texture2D>(normalPath);
            AssetImporter.GetAtPath(normalPath).assetBundleName = BundleName;
        }

        // ---- material (Standard here; the plugin swaps in the game's own shader at runtime)
        var mat = new Material(Shader.Find("Standard")) { name = "Sedimented" };
        mat.mainTexture = tex; mat.SetFloat("_Glossiness", 0.15f); mat.SetFloat("_Metallic", 0f);
        if (normalTex) { mat.EnableKeyword("_NORMALMAP"); mat.SetTexture("_BumpMap", normalTex); }
        // the sheen mask (grey: 1 on the gold, a low base elsewhere); the plugin feeds it to the game shader's smoothness/metallic slots
        string maskSrc = Path.Combine(modelDir, "mask" + suffix + ".png");
        if (File.Exists(maskSrc))
        {
            string maskPath = AssetDir + "/sedimented_mask.png";
            File.Copy(maskSrc, maskPath, true);
            AssetDatabase.ImportAsset(maskPath, ImportAssetOptions.ForceUpdate);
            var mi = (TextureImporter)AssetImporter.GetAtPath(maskPath);
            mi.maxTextureSize = 2048; mi.mipmapEnabled = true; mi.streamingMipmaps = false; mi.sRGBTexture = false; mi.textureCompression = TextureImporterCompression.CompressedHQ;
            mi.wrapMode = TextureWrapMode.Clamp; mi.filterMode = FilterMode.Bilinear;
            mi.SaveAndReimport();
            AssetImporter.GetAtPath(maskPath).assetBundleName = BundleName;
        }
        AssetDatabase.CreateAsset(mat, AssetDir + "/Sedimented.mat");

        // ---- rig
        var root = new GameObject("Sedimented");
        var bones = new Transform[m.bones.Length];
        for (int i = 0; i < m.bones.Length; i++)
        {
            var b = m.bones[i];
            var go = new GameObject(b.name);
            Vector3 p = new Vector3(b.pos[0], b.pos[1], b.pos[2]);
            go.transform.SetParent(b.parent < 0 ? root.transform : bones[b.parent], false);
            go.transform.position = root.transform.TransformPoint(p);
            bones[i] = go.transform;
        }

        // ---- mesh
        var mesh = new Mesh { name = "Sedimented" };
        mesh.indexFormat = UnityEngine.Rendering.IndexFormat.UInt32;
        int vc = m.v.Length / 3;
        var verts = new Vector3[vc]; var norms = new Vector3[vc]; var uvs = new Vector2[vc]; var weights = new BoneWeight[vc];
        for (int i = 0; i < vc; i++)
        {
            verts[i] = new Vector3(m.v[i * 3], m.v[i * 3 + 1], m.v[i * 3 + 2]);
            norms[i] = new Vector3(m.n[i * 3], m.n[i * 3 + 1], m.n[i * 3 + 2]);
            uvs[i] = new Vector2(m.uv[i * 2], m.uv[i * 2 + 1]);
            weights[i] = new BoneWeight
            {
                boneIndex0 = m.bi[i * 4], weight0 = m.bw[i * 4], boneIndex1 = m.bi[i * 4 + 1], weight1 = m.bw[i * 4 + 1],
                boneIndex2 = m.bi[i * 4 + 2], weight2 = m.bw[i * 4 + 2], boneIndex3 = m.bi[i * 4 + 3], weight3 = m.bw[i * 4 + 3],
            };
        }
        mesh.vertices = verts; mesh.normals = norms; mesh.uv = uvs; mesh.triangles = m.tri; mesh.boneWeights = weights;
        var bind = new Matrix4x4[bones.Length];
        for (int i = 0; i < bones.Length; i++) bind[i] = bones[i].worldToLocalMatrix * root.transform.localToWorldMatrix;
        mesh.bindposes = bind;
        mesh.RecalculateBounds(); mesh.RecalculateTangents();
        AssetDatabase.CreateAsset(mesh, AssetDir + "/Sedimented.mesh");

        var meshGo = new GameObject("Mesh");
        meshGo.transform.SetParent(root.transform, false);
        var smr = meshGo.AddComponent<SkinnedMeshRenderer>();
        smr.sharedMesh = mesh; smr.bones = bones; smr.rootBone = bones[0]; smr.sharedMaterial = mat;
        smr.updateWhenOffscreen = true;
        smr.localBounds = new Bounds(new Vector3(0, m.height * 0.5f, 0), new Vector3(3f, m.height + 0.5f, 3f));

        string prefabPath = AssetDir + "/Sedimented.prefab";
        PrefabUtility.SaveAsPrefabAsset(root, prefabPath);
        AssetDatabase.SaveAssets();
        AssetDatabase.ImportAsset(prefabPath, ImportAssetOptions.ForceUpdate);
        AssetImporter.GetAtPath(prefabPath).assetBundleName = BundleName;
        // everything under the folder travels in the same bundle
        foreach (var p in new[] { texPath, AssetDir + "/Sedimented.mat", AssetDir + "/Sedimented.mesh" })
            AssetImporter.GetAtPath(p).assetBundleName = BundleName;
        AssetDatabase.SaveAssets();

        // ---- previews
        RenderPreviews(root, m.height, modelDir);
        UnityEngine.Object.DestroyImmediate(root);

        // ---- bundle
        string outDir = Path.Combine(modelDir, "bundle");
        Directory.CreateDirectory(outDir);
        var manifest = BuildPipeline.BuildAssetBundles(outDir, BuildAssetBundleOptions.ChunkBasedCompression, BuildTarget.StandaloneWindows64);
        if (manifest == null) throw new Exception("asset bundle build failed");
        Debug.Log("[Sedimented] bundle written to " + outDir);
    }

    static void RenderPreviews(GameObject model, float height, string outDir)
    {
        var camGo = new GameObject("PreviewCam");
        var cam = camGo.AddComponent<Camera>();
        cam.clearFlags = CameraClearFlags.SolidColor; cam.backgroundColor = new Color(0.82f, 0.82f, 0.85f);
        cam.orthographic = true; cam.orthographicSize = height * 0.58f; cam.nearClipPlane = 0.1f; cam.farClipPlane = 50f;
        var lightGo = new GameObject("PreviewLight");
        var light = lightGo.AddComponent<Light>(); light.type = LightType.Directional; light.intensity = 0.75f; light.color = Color.white;
        lightGo.transform.rotation = Quaternion.Euler(40f, -30f, 0f);
        RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Flat; RenderSettings.ambientLight = new Color(0.32f, 0.32f, 0.36f);
        var rt = new RenderTexture(1024, 1024, 24); cam.targetTexture = rt;
        var views = new (string, float)[] { ("front", 180f), ("right", 90f), ("back", 0f), ("left", 270f), ("threequarter", 215f) };
        Vector3 center = new Vector3(0, height * 0.5f, 0);
        foreach (var (name, yaw) in views)
        {
            Vector3 dir = Quaternion.Euler(0, yaw, 0) * Vector3.forward;   // camera sits along -dir, looks at centre
            camGo.transform.position = center - dir * 10f; camGo.transform.LookAt(center);
            lightGo.transform.rotation = camGo.transform.rotation * Quaternion.Euler(35f, 25f, 0f);   // key light from over the camera's shoulder
            cam.Render();
            RenderTexture.active = rt;
            var png = new Texture2D(rt.width, rt.height, TextureFormat.RGB24, false);
            png.ReadPixels(new Rect(0, 0, rt.width, rt.height), 0, 0); png.Apply();
            RenderTexture.active = null;
            File.WriteAllBytes(Path.Combine(outDir, $"unity_preview_{name}.png"), png.EncodeToPNG());
            UnityEngine.Object.DestroyImmediate(png);
        }
        // close-ups of the head and chest (perspective, so holes behind the hair opening show up)
        var closeups = new (string, float, float, float, float)[] { ("head_front", 180f, 2.45f, 0.42f, 2.2f), ("head_side", 235f, 2.45f, 0.42f, 2.2f), ("chest", 180f, 1.75f, 0.45f, 2.4f), ("head_low", 180f, 2.45f, 0.42f, 1.6f) };
        cam.orthographic = false; cam.fieldOfView = 30f;
        foreach (var (name, yaw, cy, size, dist) in closeups)
        {
            Vector3 c = new Vector3(0, cy, 0); Vector3 dir = Quaternion.Euler(name == "head_low" ? -25f : 0f, yaw, 0) * Vector3.forward;
            camGo.transform.position = c - dir * dist; camGo.transform.LookAt(c);
            lightGo.transform.rotation = camGo.transform.rotation * Quaternion.Euler(35f, 25f, 0f);
            cam.Render(); RenderTexture.active = rt;
            var png = new Texture2D(rt.width, rt.height, TextureFormat.RGB24, false);
            png.ReadPixels(new Rect(0, 0, rt.width, rt.height), 0, 0); png.Apply(); RenderTexture.active = null;
            File.WriteAllBytes(Path.Combine(outDir, $"unity_closeup_{name}.png"), png.EncodeToPNG());
            UnityEngine.Object.DestroyImmediate(png);
        }
        cam.targetTexture = null; rt.Release();
        UnityEngine.Object.DestroyImmediate(camGo); UnityEngine.Object.DestroyImmediate(lightGo);
        Debug.Log("[Sedimented] previews written");
    }
}
