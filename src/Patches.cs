using System;
using System.Collections.Generic;
using HarmonyLib;

namespace Sedimented
{
    [HarmonyPatch]
    internal static class Patches
    {
        [HarmonyPatch(typeof(EnemyDirector), "Awake")]
        [HarmonyPrefix]
        [HarmonyPriority(800)]
        private static void BuildBeforeDirector(EnemyDirector __instance)
        {
            try { SedimentedBuilder.BuildAndRegister(__instance); }
            catch (Exception ex) { Plugin.Log.LogError("failed to build the Sedimented: " + ex); }
        }

        [HarmonyPatch(typeof(EnemyDirector), "AmountSetup")]
        [HarmonyPostfix]
        private static void ForceSpawn(EnemyDirector __instance)
        {
            if (!Plugin.AlwaysSpawn.Value || SedimentedBuilder.Setup == null) return;
            List<EnemySetup> list = __instance.enemyList;
            int i = __instance.enemyListIndex;
            if (i < list.Count) list[i] = SedimentedBuilder.Setup;
            else { list.Add(SedimentedBuilder.Setup); __instance.totalAmount++; }
        }
    }
}
