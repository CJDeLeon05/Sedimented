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

        // using things gives you away: toggling an item, firing a gun, swinging a melee weapon, arming a grenade
        [HarmonyPatch(typeof(ItemToggle), "ToggleItemLogic")]
        [HarmonyPostfix]
        private static void ItemToggled(ItemToggle __instance, bool toggle, int player)
        {
            if (toggle) SedimentedAI.ReportUse(__instance.transform.position, player);
        }

        [HarmonyPatch(typeof(ItemGun), "ShootRPC")]
        [HarmonyPostfix]
        private static void GunFired(ItemGun __instance)
        {
            SedimentedAI.ReportUse(__instance.transform.position, -1);
        }

        [HarmonyPatch(typeof(ItemMelee), "SwingHit")]
        [HarmonyPostfix]
        private static void MeleeSwung(ItemMelee __instance)
        {
            SedimentedAI.ReportUse(__instance.transform.position, -1);
        }

        [HarmonyPatch(typeof(ItemGrenade), "TickStartRPC")]
        [HarmonyPostfix]
        private static void GrenadeArmed(ItemGrenade __instance)
        {
            SedimentedAI.ReportUse(__instance.transform.position, -1);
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
