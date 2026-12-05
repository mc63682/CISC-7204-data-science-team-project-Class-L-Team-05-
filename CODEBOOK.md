# Codebook and supplied data inventory

All supplied CSV rows are retained. These are teammate-supplied extracts, not independently authenticated official downloads. No missing source workbooks have been invented.

Academic start_year Y denotes Y/(Y+1); counts are persons/classes/schools as appropriate. Missing values remain missing.

HHI=sum(type share squared), floor 0.25 for four types; PTR=students/teachers; share denominators are within stage/year. Types: free_public, free_private, nonfree_private, nonlocal_private. Stages: preprimary, primary, secondary. Expenditure is in source million units; MOP-labelled master fields inherit unverified source metadata.


## 01_birth_rate_2000_2025.csv

26 rows. Columns: Year, Rate(‰)


## 02_live_births_2010_2025.csv

16 rows. Columns: Period (Sort), Live births Number


## 03_avg_class_size_2019_2025.csv

30 rows. Columns: period, levelOfStudyTC, levelOfStudyPT, value


## 04_school_count_2000_2026.csv

26 rows. Columns: Year, Unidade


## 05_public_expenditure_2002_2024.csv

23 rows. Columns: Ano, million


## 06_students_enrolled_2010_2026.csv

16 rows. Columns: Unnamed: 0, Students enrolled Pre-primary education , Students enrolled Primary education, Students enrolled Secondary (Inclued vocational-technical) education


## 07_teachers_2010_2026.csv

16 rows. Columns: Unnamed: 0, Teacher Num, Pre-primary education Teachers Num, Primary education Teachers Num, Secondary (Inclued vocational-technical) Teachers Num


## 08_pt_ratio_2010_2026.csv

16 rows. Columns: Period (Sort), Pupil-teacher ratio Secondary education, Pupil-teacher ratio Primary education, Pupil-teacher ratio Pre-primary education


## 09_school_type_panel_2021_2026.csv

60 rows. Columns: school_year, start_year, school_type, school_type_zh, stage, stage_zh, students, classes, teachers, pupil_teacher_ratio, avg_class_size, student_share_of_stage, class_share_of_stage, teacher_share_of_stage


## 10_master_table.csv

16 rows. Columns: school_year, start_year, end_year, academic_year_label, live_births, birth_rate_per_1000, students_preprimary, students_primary, students_secondary, students_total, teachers_preprimary, teachers_primary, teachers_secondary, teachers_total, classes_preprimary, classes_primary, classes_secondary, classes_total, ptr_preprimary, ptr_primary, ptr_secondary, ptr_overall, avg_class_size_preprimary, avg_class_size_primary, avg_class_size_secondary, avg_class_size_is_computed, num_schools, students_per_school, public_expenditure_mop_million, expenditure_per_student_mop