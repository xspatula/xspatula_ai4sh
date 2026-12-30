-- Veltia wetlab import: bring two existing utility rows in line with the xlsx catalogues (2026-12-30).
--
-- insert_tabular_data is insert-only, so rerunning the utility insert leaves these rows unchanged:
--   1. ai4sh-veltia c-org: Veltia reports organic matter (Walkley-Black). The OM is now stored as the new indicator
--      som (method "Walkley-Black veltia"), and c-org = som / 1.724 with method "c-org from som van bemmelen 1.724".
--   2. The 1:1 translation "ec saturated paste o.b. 1.2.311" -> "ec iso 11265:1994" is deleted: a saturated paste
--      extract (ECe) is roughly 5-9 x EC 1:5, depending on texture, so 1:1 is wrong. EC from Veltia and i-bec then
--      keeps its native method (a mixed select asks whether to skip EC).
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

-- 2. The wrong 1:1 EC translation
DELETE FROM observation_utility.analysis_method_translate AS T
USING observation_utility.analysis_method AS S, observation_utility.analysis_method AS D
WHERE T.src_analysis_method_id = S.id AND T.dst_analysis_method_id = D.id
  AND lower(S.name) = 'ec saturated paste o.b. 1.2.311' AND lower(D.name) = 'ec iso 11265:1994';

COMMIT;

-- Check
SELECT I.name AS indicator, AM.name AS analysis_method, U.name AS unit
FROM observation_utility.provision_indicator AS PI
INNER JOIN observation_utility.provision AS P ON P.id = PI.provision_id
INNER JOIN observation_utility.indicator AS I ON I.id = PI.indicator_id
LEFT JOIN observation_utility.analysis_method AS AM ON AM.id = PI.analysis_method_id
LEFT JOIN observation_utility.unit AS U ON U.id = PI.unit_id
WHERE P.name = 'ai4sh veltia' AND I.alias IN ('c-org', 'som');

SELECT S.name AS src, D.name AS dst, T.factor
FROM observation_utility.analysis_method_translate AS T
INNER JOIN observation_utility.analysis_method AS S ON S.id = T.src_analysis_method_id
INNER JOIN observation_utility.analysis_method AS D ON D.id = T.dst_analysis_method_id
ORDER BY 1;
