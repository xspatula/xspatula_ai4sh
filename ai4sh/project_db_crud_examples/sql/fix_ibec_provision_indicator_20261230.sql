-- Bring the ai4sh-ibec provision_indicator rows in line with provision_indicator.xlsx (2026-12-30).
--
-- insert_tabular_data is insert-only: rerunning the utility insert left the draft rows of 2026-12-29 unchanged
-- (pH with iso ph 10390:2005, EC with the draft method in μs*cm^-1, the old indicator "carbonate"). This updates them
-- and removes the duplicate unit μs*cm^-1 (the same unit as us*cm^-1).
--
-- Run once, as the table owner:
--   psql -h localhost -U karttur -d ai4sh -v ON_ERROR_STOP=1 -f fix_ibec_provision_indicator_20261230.sql
-- Idempotent. The changes are recorded by the audit triggers (observation_utility: INSERT/UPDATE/DELETE).

BEGIN;

-- 1. pH and EC methods/units of ai4sh-ibec (method names compared case-insensitively: the import lowercases them)
UPDATE observation_utility.provision_indicator AS PI
SET analysis_method_id = AM.id, unit_id = U.id, updated_at = CURRENT_TIMESTAMP(1)
FROM observation_utility.provision AS P, observation_utility.indicator AS I,
     observation_utility.analysis_method AS AM, observation_utility.unit AS U
WHERE PI.provision_id = P.id AND PI.indicator_id = I.id
  AND P.name = 'ai4sh ibec' AND I.name = 'ph-h2o'
  AND lower(AM.name) = 'ph-h2o-mod-2to1' AND U.name = 'ph';

UPDATE observation_utility.provision_indicator AS PI
SET analysis_method_id = AM.id, unit_id = U.id, updated_at = CURRENT_TIMESTAMP(1)
FROM observation_utility.provision AS P, observation_utility.indicator AS I,
     observation_utility.analysis_method AS AM, observation_utility.unit AS U
WHERE PI.provision_id = P.id AND PI.indicator_id = I.id
  AND P.name = 'ai4sh ibec' AND I.alias = 'ec'
  AND lower(AM.name) = 'ec saturated paste o.b. 1.2.311' AND U.name = 'us*cm^-1';

-- 2. The draft row (ai4sh-ibec, carbonate): the i-bec data are stored as total carbonate (caco3-tot). Deleted only
--    if no i-bec measurement uses the indicator "carbonate".
DELETE FROM observation_utility.provision_indicator AS PI
USING observation_utility.provision AS P, observation_utility.indicator AS I
WHERE PI.provision_id = P.id AND PI.indicator_id = I.id
  AND P.name = 'ai4sh ibec' AND I.name = 'carbonate'
  AND NOT EXISTS (
      SELECT 1 FROM observation.observation_measurement AS OOM
      INNER JOIN observation.observation AS OO ON OO.id = OOM.observation_id
      INNER JOIN observation.observation_log AS OOL ON OOL.id = OO.observation_log_id
      WHERE OOL.provision_id = P.id AND OOM.indicator_id = I.id);

-- 3. The duplicate unit μs*cm^-1 (Greek mu). Any remaining provision_indicator rows are moved to us*cm^-1 first;
--    if another table still refers to it, the delete is skipped with a warning.
UPDATE observation_utility.provision_indicator
SET unit_id = (SELECT id FROM observation_utility.unit WHERE name = 'us*cm^-1'), updated_at = CURRENT_TIMESTAMP(1)
WHERE unit_id = (SELECT id FROM observation_utility.unit WHERE name = 'μs*cm^-1');

DO $$
BEGIN
    DELETE FROM observation_utility.unit WHERE name = 'μs*cm^-1';
EXCEPTION WHEN foreign_key_violation THEN
    RAISE WARNING 'unit μs*cm^-1 is still referenced (%) - not deleted', SQLERRM;
END $$;

COMMIT;

-- Check: the ai4sh-ibec rows as they are now
SELECT I.name AS indicator, AM.name AS analysis_method, U.name AS unit
FROM observation_utility.provision_indicator AS PI
INNER JOIN observation_utility.provision AS P ON P.id = PI.provision_id
INNER JOIN observation_utility.indicator AS I ON I.id = PI.indicator_id
LEFT JOIN observation_utility.analysis_method AS AM ON AM.id = PI.analysis_method_id
LEFT JOIN observation_utility.unit AS U ON U.id = PI.unit_id
WHERE P.name = 'ai4sh ibec'
ORDER BY I.name;
