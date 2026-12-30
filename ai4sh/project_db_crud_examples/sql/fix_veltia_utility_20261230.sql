-- Veltia wetlab import: bring two existing utility rows in line with the xlsx catalogues (2026-12-30).
--
-- insert_tabular_data is insert-only, so rerunning the utility insert leaves these rows unchanged:
--   1. ai4sh-veltia c-org: Veltia reports organic matter (Walkley-Black). The OM is now stored as the new indicator
--      som (method "Walkley-Black veltia"), and c-org = som / 1.724 with method "c-org from som van bemmelen 1.724".
--   (A step 2 that deleted the 1:1 EC translation was removed 2026-12-30: the xlsx row is now the texture function
--    ece_to_ec15_texture, and deleting it would remove that. On a rebuilt database this file is not needed at all:
--    the xlsx already has the derived c-org method.)
--
-- Run AFTER the utility insert (the new method must exist), as the table owner:
--   psql -h localhost -U karttur -d ai4sh -v ON_ERROR_STOP=1 -f fix_veltia_utility_20261230.sql
-- Idempotent. The changes are recorded by the audit triggers.

BEGIN;

-- 1. ai4sh-veltia c-org -> the derived method (only while no Veltia c-org measurement exists)
UPDATE observation_utility.provision_indicator AS PI
SET analysis_method_id = AM.id, updated_at = CURRENT_TIMESTAMP(1)
FROM observation_utility.provision AS P, observation_utility.indicator AS I,
     observation_utility.analysis_method AS AM
WHERE PI.provision_id = P.id AND PI.indicator_id = I.id
  AND P.name = 'ai4sh veltia' AND I.alias = 'c-org'
  AND lower(AM.name) = 'c-org from som van bemmelen 1.724';

COMMIT;

-- Check
SELECT I.name AS indicator, AM.name AS analysis_method, U.name AS unit
FROM observation_utility.provision_indicator AS PI
INNER JOIN observation_utility.provision AS P ON P.id = PI.provision_id
INNER JOIN observation_utility.indicator AS I ON I.id = PI.indicator_id
LEFT JOIN observation_utility.analysis_method AS AM ON AM.id = PI.analysis_method_id
LEFT JOIN observation_utility.unit AS U ON U.id = PI.unit_id
WHERE P.name = 'ai4sh veltia' AND I.alias IN ('c-org', 'som');
