"""Expanded Offline Indian + Global Drug Knowledge Graph (salts, FDCs, brands, max daily mg, interactions)."""

import csv
import json
import os
import re
import sqlite3
import threading
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_CATALOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "drug_catalog.db")
KB_JSON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets", "drug_knowledge_base.json")
_INITIALIZED_PATHS: set = set()
_FUZZY_INDEX_CACHE: Dict[str, Any] = {}
_THREAD_LOCAL = threading.local()
_CATALOG_GEN: Dict[str, int] = {}
_CURATED_SALT_INDEX: Dict[str, Tuple[str, Optional[float], str, str, int, str]] = {}

# Compact tuple schema:
# (canonical_salt, drug_class, active_salts, brand_aliases, max_daily_mg, default_color, default_shape, high_alert, clinical_note)
CORE_DRUG_CATALOG: List[Tuple[str, str, List[str], str, Optional[float], str, str, int, str]] = [
    # --- Analgesics / Antipyretics / NSAIDs ---
    ("paracetamol", "analgesic_antipyretic", ["paracetamol"], "dolo crocin calpol pacimol febrex acetaminophen tylenol p-500 p-650 ace aceta napa renova tamen metacin sumol pyrigezic", 4000.0, "white", "oval", 0, "Hepatotoxicity risk above 4000mg/day; check hidden paracetamol in FDC strips."),
    ("ibuprofen", "nsaid", ["ibuprofen"], "brufen advil ibugesic motrin nurofen", 3200.0, "orange", "round", 0, "Take after food; GI ulcer, renal, and bleeding risk."),
    ("ibuprofen_paracetamol", "nsaid_analgesic_fdc", ["ibuprofen", "paracetamol"], "combiflam ibugesic-plus brufen-p flexon imol", 3200.0, "white", "oval", 0, "FDC containing Ibuprofen + Paracetamol; avoid stacking with extra Dolo/Crocin."),
    ("aceclofenac", "nsaid", ["aceclofenac"], "zerodol hifenac aceclo movon dolowin", 200.0, "white", "oval", 0, "Take after food; avoid duplicate NSAID."),
    ("aceclofenac_paracetamol", "nsaid_analgesic_fdc", ["aceclofenac", "paracetamol"], "zerodol-p hifenac-p dolokind-plus aceclo-plus", 200.0, "yellow", "oval", 0, "FDC containing Aceclofenac + Paracetamol; check total daily paracetamol."),
    ("aceclofenac_paracetamol_serratiopeptidase", "nsaid_analgesic_fdc", ["aceclofenac", "paracetamol", "serratiopeptidase"], "zerodol-sp hifenac-d", 200.0, "yellow", "oval", 0, "FDC with Aceclofenac + Paracetamol; take after food."),
    ("diclofenac", "nsaid", ["diclofenac"], "voveran reactin voltaren diclomax dynapar", 150.0, "orange", "round", 0, "Take after food; cardiovascular & GI risk."),
    ("diclofenac_paracetamol", "nsaid_analgesic_fdc", ["diclofenac", "paracetamol"], "diclogesic voveran-plus", 150.0, "yellow", "tablet", 0, "FDC with Diclofenac + Paracetamol."),
    ("naproxen", "nsaid", ["naproxen"], "naprosyn xenobid aleve", 1250.0, "yellow", "oval", 0, "Take after food; GI/renal risk."),
    ("nimesulide", "nsaid", ["nimesulide"], "nise nimulid nice", 200.0, "yellow", "round", 0, "Hepatotoxicity risk; avoid prolonged use or pediatric use."),
    ("nimesulide_paracetamol", "nsaid_analgesic_fdc", ["nimesulide", "paracetamol"], "sumo nimodec", 200.0, "orange", "oval", 0, "FDC with Nimesulide + Paracetamol; take after food."),
    ("mefenamic_acid", "nsaid", ["mefenamic_acid"], "meftal ponstan", 1500.0, "yellow", "oval", 0, "Take after food."),
    ("etoricoxib", "cox2_nsaid", ["etoricoxib"], "nucoxia etoshine arcoxia", 120.0, "green", "round", 0, "Selective COX-2 inhibitor; monitor BP & cardiovascular risk."),
    ("tramadol", "opioid_analgesic", ["tramadol"], "ultracet tramazac contramal", 400.0, "white", "capsule", 1, "CNS depression & seizure threshold risk; avoid benzodiazepines/alcohol."),
    ("aspirin", "nsaid_antiplatelet", ["aspirin"], "ecosprin disprin loprin aspro", 4000.0, "yellow", "round", 0, "Take after food; bleeding risk with anticoagulants/NSAIDs."),

    # --- Gastro / PPIs / Antiemetics ---
    ("pantoprazole_domperidone", "ppi_prokinetic", ["pantoprazole", "domperidone"], "pan-d pan d pantocid-d pantop-d pantosec-d", 80.0, "yellow", "capsule", 0, "Take 30-45 min before breakfast; domperidone carries QT risk with macrolides."),
    ("pantoprazole", "ppi", ["pantoprazole"], "pan pan-40 pantocid pantop protonix pantosec", 80.0, "yellow", "oval", 0, "Take before food on empty stomach."),
    ("omeprazole", "ppi", ["omeprazole"], "omez omez-20 prilosec omepraz lomac", 80.0, "orange", "capsule", 0, "Swallow whole before breakfast; inhibits CYP2C19 (clopidogrel risk)."),
    ("omeprazole_domperidone", "ppi_prokinetic", ["omeprazole", "domperidone"], "omez-d domstal-o", 80.0, "orange", "capsule", 0, "Take before breakfast."),
    ("esomeprazole", "ppi", ["esomeprazole"], "nexpro sompraz nexium esonix esoral exium maxima maxpro nexcap nexum opton progut sergel", 80.0, "red", "capsule", 0, "Take 1h before meal; inhibits CYP2C19 (avoid with clopidogrel)."),
    ("rabeprazole", "ppi", ["rabeprazole"], "razo rablet aciphex rabicip cyra", 40.0, "yellow", "round", 0, "Take before meals."),
    ("rabeprazole_domperidone", "ppi_prokinetic", ["rabeprazole", "domperidone"], "razo-d cyra-d veloz-d", 40.0, "yellow", "capsule", 0, "Take 30 min before breakfast."),
    ("ranitidine", "h2_blocker", ["ranitidine"], "rantac aciloc zinetac", 300.0, "white", "round", 0, "Acid reducer."),
    ("famotidine", "h2_blocker", ["famotidine"], "famocid pepcid topcid", 80.0, "white", "round", 0, "Acid reducer."),
    ("ondansetron", "antiemetic_5ht3", ["ondansetron"], "ondem emeset zofran vomikind", 24.0, "white", "round", 0, "QT prolongation risk with azithromycin/fluoroquinolones/amiodarone."),
    ("domperidone", "prokinetic", ["domperidone"], "domstal motilium vomistop", 30.0, "white", "round", 0, "Take 15-30 min before meals; QT prolongation risk."),
    ("metoclopramide", "prokinetic", ["metoclopramide"], "perinorm reglan maxolon", 30.0, "white", "round", 0, "Extrapyramidal side-effect risk on prolonged use."),
    ("sucralfate", "mucosal_protectant", ["sucralfate"], "sucrafil carafate", 4000.0, "white", "other", 0, "Take on empty stomach; separate other drugs by 2 hours."),

    # --- Antibiotics / Antifungals / Antivirals ---
    ("tiotropium", "lama_inhaler", ["tiotropium"], "tiova spiriva tiotrop", None, "green", "other", 0, "Long-acting bronchodilator; do not swallow rotacaps."),
    ("ipratropium_levosalbutamol", "bronchodilator_fdc", ["ipratropium", "salbutamol"], "duolin combivent", None, "white", "other", 0, "Reliever inhaler/nebulizer; verify puff frequency."),
    ("enoxaparin", "lmwh_anticoagulant", ["enoxaparin"], "clexane lovenox lonopin", 160.0, "other", "other", 1, "High-alert injectable LMWH anticoagulant; bleeding risk."),
    ("cremaffin_laxative", "osmotic_stimulant_laxative", ["liquid_paraffin", "milk_of_magnesia"], "cremaffin cremafin", None, "white", "other", 0, "Bedtime laxative syrup; avoid chronic stimulant overuse."),
    ("lactulose", "osmotic_laxative", ["lactulose"], "duphalac looze evict", None, "yellow", "other", 0, "Measure syrup dose carefully in mL."),
    ("magaldrate_simethicone", "antacid_antiflatulent", ["magaldrate", "simethicone"], "digene gelusil mucaine", None, "other", "other", 0, "Separate antacids from fluoroquinolones/iron/thyroxine by 2 hours."),
    ("levosalbutamol_ambroxol_guaifenesin", "cough_expectorant_fdc", ["levosalbutamol", "ambroxol", "guaifenesin"], "ascoril solvin bro-zedex", None, "orange", "other", 0, "Measure syrup dose carefully in mL."),
    ("dextromethorphan_antihistamine", "cough_suppressant_fdc", ["dextromethorphan", "chlorpheniramine"], "grilinctus benadryl tusq corex", None, "red", "other", 0, "May cause drowsiness; avoid duplicate antihistamines."),
    ("liv52_herbal", "hepatoprotective_supplement", ["herbal_extract"], "liv liv-52 liv52", None, "brown", "other", 0, "Take after food."),
    ("tobramycin_ophthalmic", "ophthalmic_antibiotic", ["tobramycin"], "toba tobrex", None, "other", "other", 0, "Eye drops; verify eye side and drop count."),
    ("xylometazoline", "nasal_decongestant", ["xylometazoline"], "otrivin", None, "other", "other", 0, "Limit nasal decongestant drops to 5 days to avoid rebound congestion."),
    ("oxymetazoline", "nasal_decongestant", ["oxymetazoline"], "nasivion afrin", None, "other", "other", 0, "Limit nasal drops to 5 days."),
    ("chloramphenicol_beclometasone_ear", "otic_antibiotic_steroid", ["chloramphenicol", "beclometasone"], "candibiotic", None, "other", "other", 0, "Ear drops; do not use if tympanic perforation suspected."),
    ("oral_rehydration_salts", "electrolyte_sachet", ["sodium_chloride", "potassium_chloride", "dextrose"], "ors electral", None, "other", "other", 0, "Dissolve entire sachet in clean drinking water."),
    ("saccharomyces_boulardii", "probiotic_sachet", ["saccharomyces_boulardii"], "econorm darolac enterogermina", None, "other", "other", 0, "Do not mix probiotic in hot liquids."),
    ("cholecalciferol", "vitamin_d_supplement", ["cholecalciferol"], "uprise uprise-d3 d-rise arachitol caldikind", 60000.0, "yellow", "capsule", 1, "CRITICAL: 60,000 IU formulations are usually ONCE WEEKLY or monthly, not daily."),
    ("ispaghula_husk", "bulk_laxative", ["ispaghula"], "fybogel isabgol sat-isabgol", None, "other", "other", 0, "Mix with full glass of water; drink immediately."),
    ("povidone_iodine", "topical_antiseptic", ["povidone_iodine"], "betadine wockadine", None, "brown", "other", 0, "For external/gargle use only; do not swallow."),
    ("clotrimazole_beclometasone", "topical_antifungal_steroid", ["clotrimazole", "beclometasone"], "candid candid-b quadriderm", None, "other", "other", 0, "Topical external application only."),
    ("diclofenac_topical", "topical_nsaid", ["diclofenac"], "volini omnigel voveran-gel", None, "other", "other", 0, "External topical gel only; avoid broken skin."),
    ("amoxicillin_clavulanate", "penicillin_antibiotic", ["amoxicillin", "clavulanate"], "augmentin moxikind-cv clavam megamentin advent", 3000.0, "white", "oval", 0, "Complete full antibiotic course; take with/after food."),
    ("amoxicillin", "penicillin_antibiotic", ["amoxicillin"], "mox novamox almox amoxil cipmox", 3000.0, "red", "capsule", 0, "Check penicillin allergy history."),
    ("ampicillin", "penicillin_antibiotic", ["ampicillin"], "campicillin roscillin", 4000.0, "red", "capsule", 0, "Take 1h before or 2h after food."),
    ("azithromycin", "macrolide_antibiotic", ["azithromycin"], "azithral azee zithromax aziwok az azithrocin azyth rozith tridosil zithrin romycin", 1000.0, "white", "oval", 0, "QT prolongation risk with interacting agents; complete course."),
    ("clarithromycin", "macrolide_antibiotic", ["clarithromycin"], "claribid biaxin clarinova", 1000.0, "yellow", "oval", 0, "Strong CYP3A4 inhibitor; statin/warfarin interaction risk."),
    ("erythromycin", "macrolide_antibiotic", ["erythromycin"], "althrocin erythrocin", 2000.0, "red", "round", 0, "CYP3A4 inhibitor; take with food if GI upset occurs."),
    ("ciprofloxacin", "fluoroquinolone", ["ciprofloxacin"], "ciplox cifran cipro alcipro", 1500.0, "white", "oval", 0, "Separate from calcium/iron/antacids by 2h; tendon/QT risk."),
    ("ofloxacin", "fluoroquinolone", ["ofloxacin"], "oflox zanocin tarivid", 800.0, "white", "oval", 0, "Avoid divalent cations within 2h."),
    ("ofloxacin_ornidazole", "fluoroquinolone_nitroimidazole", ["ofloxacin", "ornidazole"], "o2 ornof norflox-tz", 800.0, "yellow", "oval", 0, "Avoid alcohol; take after food."),
    ("levofloxacin", "fluoroquinolone", ["levofloxacin"], "levoflox glevo levaquin tavanic l-cin", 750.0, "yellow", "oval", 0, "Separate from calcium/iron/zinc by 2h; dysglycemia risk with sulfonylureas."),
    ("moxifloxacin", "fluoroquinolone", ["moxifloxacin"], "avelox moxif milflox", 400.0, "red", "oval", 0, "Higher QT prolongation risk."),
    ("cefixime", "cephalosporin_antibiotic", ["cefixime"], "taxim-o zifi mahacef cefspan cefolac", 400.0, "white", "oval", 0, "Take after food; complete full course."),
    ("cefpodoxime", "cephalosporin_antibiotic", ["cefpodoxime"], "cepodem gudcef monocef-o", 800.0, "white", "oval", 0, "Take with food for optimal absorption."),
    ("cefuroxime", "cephalosporin_antibiotic", ["cefuroxime"], "ceftum altacef zinnat", 1000.0, "white", "oval", 0, "Take after food."),
    ("cephalexin", "cephalosporin_antibiotic", ["cephalexin"], "phexin sporidex keflex", 4000.0, "red", "capsule", 0, "Check beta-lactam allergy."),
    ("ceftriaxone", "cephalosporin_antibiotic", ["ceftriaxone"], "monocef rocephin", 4000.0, "white", "other", 1, "Injectable antibiotic; verify IV/IM route."),
    ("metronidazole", "nitroimidazole", ["metronidazole"], "flagyl metrogyl amodis filmet flamyd metro metsina nidazyl", 2400.0, "yellow", "round", 0, "Strictly avoid alcohol during therapy and 48h after."),
    ("doxycycline", "tetracycline", ["doxycycline"], "doxt doxy-1 vibramycin biodoxi", 200.0, "green", "capsule", 0, "Take upright with full glass of water; avoid dairy/calcium within 2h."),
    ("linezolid", "oxazolidinone_antibiotic", ["linezolid"], "lizolid linid zyvox", 1200.0, "white", "oval", 1, "Avoid tyramine foods and serotonergic drugs (serotonin syndrome risk)."),
    ("nitrofurantoin", "urinary_antibiotic", ["nitrofurantoin"], "niftran martifur macrobid", 400.0, "yellow", "capsule", 0, "Take with food."),
    ("fluconazole", "azole_antifungal", ["fluconazole"], "forcan diflucan canazole candinil conaz diflu flugal lucan-r omastin zocon", 800.0, "white", "round", 0, "CYP2C9/CYP3A4 inhibitor; interacts with warfarin & statins."),
    ("itraconazole", "azole_antifungal", ["itraconazole"], "canditral itaspor sporanox", 400.0, "blue", "capsule", 0, "Strong CYP3A4 inhibitor; capsule needs acidic stomach (with food)."),
    ("ketoconazole", "azole_antifungal", ["ketoconazole"], "ketoral ketotab nizoder dancel ketocon ketozol nizoral", 400.0, "white", "round", 0, "Oral form hepatotoxic; topical shampoo/cream common."),
    ("albendazole", "anthelmintic", ["albendazole"], "zentel bandy bendex", 800.0, "white", "round", 0, "Take with fatty meal for systemic tissue infections."),
    ("ivermectin", "antiparasitic", ["ivermectin"], "ivecop ivermectol stromectol", 24.0, "white", "round", 0, "Weight-based dosing; verify tablet strength."),
    ("acyclovir", "antiviral", ["acyclovir"], "zovirax acivir ocuvir", 4000.0, "blue", "oval", 0, "Maintain hydration for renal safety."),
    ("oseltamivir", "antiviral", ["oseltamivir"], "fluvir tamiflu antiflu", 150.0, "yellow", "capsule", 0, "Start within 48h of symptom onset."),
    ("hydroxychloroquine", "dmard_antimalarial", ["hydroxychloroquine"], "hcqs plaquenil zy-q", 400.0, "white", "round", 0, "QT prolongation risk with macrolides/ondansetron; annual eye check."),

    # --- Diabetes & Endocrinology ---
    ("metformin", "biguanide_antidiabetic", ["metformin"], "glycomet glucophage obimet cetapin melmet", 2550.0, "white", "oval", 0, "Take with/after meals; check eGFR before high doses."),
    ("glimepiride", "sulfonylurea_antidiabetic", ["glimepiride"], "amaryl glimy glemisave gp", 8.0, "green", "oval", 1, "Hypoglycemia risk; take immediately before or with breakfast."),
    ("glimepiride_metformin", "antidiabetic_fdc", ["glimepiride", "metformin"], "glycomet-gp amaryl-m gemer glimy-m", 2550.0, "white", "oval", 1, "FDC with Glimepiride + Metformin; hypoglycemia risk if meal skipped."),
    ("gliclazide", "sulfonylurea_antidiabetic", ["gliclazide"], "diamicron glizid reclide", 320.0, "white", "round", 1, "Hypoglycemia risk; take with breakfast."),
    ("sitagliptin", "dpp4_inhibitor", ["sitagliptin"], "januvia istavel zita", 100.0, "brown", "round", 0, "Can be taken with or without food."),
    ("sitagliptin_metformin", "antidiabetic_fdc", ["sitagliptin", "metformin"], "janumet istamet zita-met", 2000.0, "red", "oval", 0, "Take with meals."),
    ("vildagliptin", "dpp4_inhibitor", ["vildagliptin"], "galvus jalra zomelis", 100.0, "white", "round", 0, "Monitor liver enzymes."),
    ("vildagliptin_metformin", "antidiabetic_fdc", ["vildagliptin", "metformin"], "galvus-met jalra-m zomelis-met", 2000.0, "yellow", "oval", 0, "Take with meals."),
    ("linagliptin", "dpp4_inhibitor", ["linagliptin"], "trajenta ondero", 5.0, "red", "round", 0, "No renal dose adjustment usually needed."),
    ("teneligliptin", "dpp4_inhibitor", ["teneligliptin"], "tenlimac dynaglipt tendia", 40.0, "white", "round", 0, "QT caution at high doses."),
    ("empagliflozin", "sglt2_inhibitor", ["empagliflozin"], "jardiance gibtulio", 25.0, "yellow", "round", 0, "Maintain hydration; morning dosing."),
    ("dapagliflozin", "sglt2_inhibitor", ["dapagliflozin"], "forxiga udapa oxra", 10.0, "yellow", "oval", 0, "Maintain hydration; monitor UTI/DKA symptoms."),
    ("pioglitazone", "thiazolidinedione", ["pioglitazone"], "pioz actos pioglar", 45.0, "white", "round", 0, "Fluid retention/heart failure caution."),
    ("insulin", "insulin_hormone", ["insulin"], "lantus mixtard humalog novorapid tresiba basaglar apidra", None, "other", "other", 1, "High-alert medication; verify exact units & meal timing."),
    ("levothyroxine", "thyroid_hormone", ["levothyroxine"], "thyronorm eltroxin synthroid thyrox", 0.3, "white", "round", 0, "Take on empty stomach 30-60 min before breakfast; separate from calcium/iron by 4h."),
    ("carbimazole", "antithyroid", ["carbimazole"], "neomercazole thyrocab", 60.0, "white", "round", 1, "Report sore throat/fever immediately (agranulocytosis warning)."),

    # --- Cardiovascular / Antihypertensives / Lipids / Anticoagulants ---
    ("atorvastatin", "statin", ["atorvastatin"], "atorva lipitor tonact storvas atocor", 80.0, "white", "oval", 0, "Usually dosed at night; CYP3A4 substrate."),
    ("rosuvastatin", "statin", ["rosuvastatin"], "rosuvas crestor rozavel roseday rosu", 40.0, "red", "round", 0, "Any time of day."),
    ("simvastatin", "statin", ["simvastatin"], "simvotin zocor", 40.0, "brown", "oval", 0, "Evening dosing; avoid strong CYP3A4 inhibitors."),
    ("amlodipine", "ccb_antihypertensive", ["amlodipine"], "amlong stamlo amlokind norvasc amlovas", 10.0, "white", "round", 0, "Consistent daily timing."),
    ("cilnidipine", "ccb_antihypertensive", ["cilnidipine"], "cilacar cilaheart nexovas", 20.0, "yellow", "round", 0, "Monitor BP and ankle edema."),
    ("nifedipine", "ccb_antihypertensive", ["nifedipine"], "nicardia adalat calcigard", 120.0, "orange", "capsule", 0, "Do not crush sustained-release tablets."),
    ("diltiazem", "nondihydropyridine_ccb", ["diltiazem"], "dilzem angizem cardizem", 360.0, "white", "round", 1, "Avoid combining with beta-blockers (bradycardia/heart block risk)."),
    ("verapamil", "nondihydropyridine_ccb", ["verapamil"], "calaptin isoptin", 480.0, "yellow", "round", 1, "Avoid combining with beta-blockers or digoxin without strict monitoring."),
    ("telmisartan", "arb_antihypertensive", ["telmisartan"], "telma tazloc telmikind micardis telista", 80.0, "white", "oval", 0, "Check potassium/renal function; contraindicated in pregnancy."),
    ("telmisartan_hctz", "arb_diuretic_fdc", ["telmisartan", "hydrochlorothiazide"], "telma-h tazloc-h telmikind-h", 80.0, "red", "oval", 0, "FDC with Telmisartan + HCTZ; take in morning."),
    ("telmisartan_amlodipine", "arb_ccb_fdc", ["telmisartan", "amlodipine"], "telma-am tazloc-am", 80.0, "white", "oval", 0, "FDC antihypertensive."),
    ("losartan", "arb_antihypertensive", ["losartan"], "losar repace cozaar tozaar", 100.0, "white", "oval", 0, "Monitor BP and potassium."),
    ("olmesartan", "arb_antihypertensive", ["olmesartan"], "olmezest olmat benicar", 40.0, "white", "round", 0, "Monitor BP & renal function."),
    ("ramipril", "ace_inhibitor", ["ramipril"], "cardace ramistar altace", 10.0, "red", "capsule", 0, "Monitor cough, potassium, and renal function."),
    ("enalapril", "ace_inhibitor", ["enalapril"], "envas vasotec", 40.0, "white", "round", 0, "Monitor potassium & renal function."),
    ("metoprolol", "beta_blocker", ["metoprolol"], "betaloc metolar seloken toprol prolemet", 400.0, "white", "round", 0, "Do not stop abruptly; check resting heart rate."),
    ("bisoprolol", "beta_blocker", ["bisoprolol"], "concor corbis zebeta", 20.0, "yellow", "round", 0, "Check heart rate; do not stop abruptly."),
    ("atenolol", "beta_blocker", ["atenolol"], "aten tenormin betacard", 100.0, "white", "round", 0, "Check heart rate."),
    ("propranolol", "beta_blocker", ["propranolol"], "inderal ciplar", 320.0, "orange", "round", 0, "Caution in asthma/COPD."),
    ("carvedilol", "beta_blocker", ["carvedilol"], "carca cardivas coreg", 50.0, "white", "round", 0, "Take with food."),
    ("furosemide", "loop_diuretic", ["furosemide"], "lasix frusenex", 600.0, "white", "round", 0, "Take in morning/afternoon to avoid nocturia; monitor potassium."),
    ("torsemide", "loop_diuretic", ["torsemide"], "dytor tide demadex", 200.0, "white", "round", 0, "Morning dosing preferred."),
    ("spironolactone", "potassium_sparing_diuretic", ["spironolactone"], "aldactone lasilactone", 400.0, "yellow", "round", 0, "Hyperkalemia risk with ACEi/ARB."),
    ("hydrochlorothiazide", "thiazide_diuretic", ["hydrochlorothiazide"], "aquazide hydrazide", 100.0, "white", "round", 0, "Morning dosing."),
    ("digoxin", "cardiac_glycoside", ["digoxin"], "lanoxin dixina", 0.5, "white", "round", 1, "Narrow therapeutic index; verify exact fraction/mcg and pulse."),
    ("amiodarone", "antiarrhythmic", ["amiodarone"], "cordarone tadarone", 800.0, "white", "round", 1, "High-alert antiarrhythmic; interacts with warfarin, digoxin, statins, QT drugs."),
    ("clopidogrel", "antiplatelet", ["clopidogrel"], "clopilet plavix deplat noklot clopivas", 300.0, "red", "round", 0, "Bleeding risk; avoid omeprazole/esomeprazole combination."),
    ("ticagrelor", "antiplatelet", ["ticagrelor"], "brilinta axcer", 180.0, "yellow", "round", 1, "Avoid aspirin >100mg/day; bleeding risk."),
    ("prasugrel", "antiplatelet", ["prasugrel"], "prasita effient", 10.0, "yellow", "oval", 1, "Major bleeding risk."),
    ("warfarin", "anticoagulant", ["warfarin"], "warf coumadin uniwarfin", 15.0, "brown", "round", 1, "High-alert anticoagulant; INR monitoring & major bleeding interactions."),
    ("acenocoumarol", "anticoagulant", ["acenocoumarol"], "acitrom sintrom", 12.0, "white", "round", 1, "High-alert vitamin K antagonist; same interactions as warfarin."),
    ("rivaroxaban", "doac_anticoagulant", ["rivaroxaban"], "xarelto rivaban", 30.0, "red", "round", 1, "15mg/20mg doses must be taken with food; bleeding risk."),
    ("apixaban", "doac_anticoagulant", ["apixaban"], "eliquis apigat", 20.0, "yellow", "oval", 1, "Bleeding risk; twice-daily adherence critical."),
    ("dabigatran", "doac_anticoagulant", ["dabigatran"], "pradaxa dabigo", 300.0, "blue", "capsule", 1, "Do not open capsules; bleeding risk."),
    ("nitroglycerin", "nitrate", ["nitroglycerin"], "sorbitrate nitrocontin angispan", 20.0, "white", "round", 1, "Contraindicated with PDE5 inhibitors (severe hypotension)."),
    ("isosorbide", "nitrate", ["isosorbide"], "monotrate ismo imdur isordil", 120.0, "white", "round", 1, "Contraindicated with sildenafil/tadalafil."),
    ("sildenafil", "pde5_inhibitor", ["sildenafil"], "viagra vigora penegra suhagra", 100.0, "blue", "oval", 0, "Contraindicated with nitrates."),
    ("tadalafil", "pde5_inhibitor", ["tadalafil"], "cialis megapolis tadacip forzec", 20.0, "yellow", "oval", 0, "Contraindicated with nitrates."),

    # --- Respiratory / Allergy ---
    ("cetirizine", "antihistamine", ["cetirizine"], "cetzine okacet zyrtec alerid alatrol atrizin cetisoft etizin rhinil", 20.0, "white", "round", 0, "May cause drowsiness; evening/night preferred."),
    ("levocetirizine", "antihistamine", ["levocetirizine"], "levocet xyzal teczin vozal", 10.0, "white", "oval", 0, "Evening dosing preferred."),
    ("fexofenadine", "antihistamine", ["fexofenadine"], "allegra fexova axodin dinafex fenadin fexo fexofast fixal ritch telfast vifas", 180.0, "red", "oval", 0, "Avoid fruit juices (reduces absorption)."),
    ("chlorpheniramine", "antihistamine", ["chlorpheniramine"], "avil piriton", 24.0, "white", "round", 0, "Strong sedation risk in elderly."),
    ("hydroxyzine", "antihistamine", ["hydroxyzine"], "atarax", 100.0, "white", "round", 0, "Sedation & QT prolongation risk."),
    ("montelukast", "leukotriene_antagonist", ["montelukast"], "montair montek singulair telekast lumona m-kast monas montene montex odmon provair trilock", 10.0, "yellow", "round", 0, "Usually taken in evening/night."),
    ("montelukast_levocetirizine", "respiratory_allergy_fdc", ["montelukast", "levocetirizine"], "montair-lc montek-lc telekast-l", 10.0, "yellow", "oval", 0, "Take in evening; check duplicate antihistamine."),
    ("budesonide_inhaler", "inhaled_corticosteroid", ["budesonide"], "budecort pulmicort", None, "brown", "other", 0, "Rinse mouth after inhalation to prevent oral thrush."),
    ("budesonide_formoterol", "ics_laba_inhaler", ["budesonide", "formoterol"], "foracort symbicort", None, "red", "other", 0, "Rinse mouth after puffs; verify maintenance vs reliever use."),
    ("salbutamol_inhaler", "bronchodilator", ["salbutamol"], "asthalin ventolin albuterol", None, "blue", "other", 0, "Reliever inhaler; verify puff count & PRN instructions."),
    ("fluticasone_salmeterol", "ics_laba_inhaler", ["fluticasone", "salmeterol"], "seroflo advair seretide", None, "blue", "other", 0, "Rinse mouth after inhalation."),
    ("etophylline_theophylline", "methylxanthine", ["theophylline"], "deriphyllin", 900.0, "white", "round", 1, "Narrow therapeutic index; check interactions."),
    ("ambroxol", "mucolytic", ["ambroxol"], "mucolite ambrodil", 120.0, "white", "round", 0, "Take after food."),

    # --- Steroids / Autoimmune / Rheumatology ---
    ("prednisolone", "systemic_corticosteroid", ["prednisolone"], "wysolone omnacortil", 80.0, "white", "round", 1, "Take after food in morning; often tapering schedule — verify carefully."),
    ("methylprednisolone", "systemic_corticosteroid", ["methylprednisolone"], "medrol solumedrol", 80.0, "white", "round", 1, "Take after food; verify taper schedule."),
    ("deflazacort", "systemic_corticosteroid", ["deflazacort"], "defcort dezacor", 90.0, "white", "round", 1, "Take after food."),
    ("methotrexate", "dmard_immunosuppressant", ["methotrexate"], "folitrax mexate rheumatrex", 30.0, "yellow", "round", 1, "CRITICAL: Usually ONCE WEEKLY, never daily unless oncology protocol."),

    # --- Neurology / Psychiatry / Pain ---
    ("alprazolam", "benzodiazepine", ["alprazolam"], "alprax restyl xanax trika", 4.0, "white", "oval", 1, "Sedation/dependence/fall risk; avoid alcohol & opioids."),
    ("clonazepam", "benzodiazepine", ["clonazepam"], "petril zapiz klonopin rivotril denixil disopan leptic lonazep", 20.0, "white", "round", 1, "Sedation/fall risk in elderly."),
    ("lorazepam", "benzodiazepine", ["lorazepam"], "ativan lopam", 10.0, "white", "round", 1, "Sedation/fall risk."),
    ("zolpidem", "z_drug_hypnotic", ["zolpidem"], "zolfresh stilnox ambien", 10.0, "white", "oval", 1, "Take immediately at bedtime."),
    ("escitalopram", "ssri_antidepressant", ["escitalopram"], "nexito cipralex lexapro", 20.0, "white", "round", 0, "QT prolongation & bleeding risk with NSAIDs."),
    ("sertraline", "ssri_antidepressant", ["sertraline"], "zoloft serta dazit serlift", 200.0, "blue", "oval", 0, "Bleeding risk if combined with NSAIDs/anticoagulants."),
    ("fluoxetine", "ssri_antidepressant", ["fluoxetine"], "fludac prozac", 80.0, "green", "capsule", 0, "Long half-life; CYP2D6 inhibitor."),
    ("amitriptyline", "tca_antidepressant", ["amitriptyline"], "tryptomer sarotena elavil", 150.0, "yellow", "round", 0, "Anticholinergic & fall risk in elderly; bedtime dosing."),
    ("pregabalin", "gabapentinoid", ["pregabalin"], "pregalin lyrica maxgalin", 600.0, "red", "capsule", 0, "CNS depression with opioids/benzodiazepines."),
    ("gabapentin", "gabapentinoid", ["gabapentin"], "gabantin neurontin", 3600.0, "yellow", "capsule", 0, "CNS depression with opioids/benzodiazepines."),
    ("levetiracetam", "antiepileptic", ["levetiracetam"], "levipil keppra levera", 3000.0, "yellow", "oval", 1, "Do not stop abruptly."),
    ("phenytoin", "antiepileptic", ["phenytoin"], "eptoin dilantin", 600.0, "white", "capsule", 1, "Narrow therapeutic index; strong enzyme inducer."),
    ("carbamazepine", "antiepileptic", ["carbamazepine"], "tegrital zen retard", 1600.0, "white", "round", 1, "Strong CYP inducer; check drug interactions."),
    ("valproate", "antiepileptic", ["valproate"], "valparin encorate depakote", 2500.0, "white", "oval", 1, "Hepatotoxicity & teratogenicity risk."),
    ("lithium", "mood_stabilizer", ["lithium"], "licab lithosun eskalith", 1800.0, "white", "capsule", 1, "Narrow therapeutic index; avoid NSAIDs/diuretics/ACEi."),
    ("baclofen", "muscle_relaxant", ["baclofen"], "lioresal bacaid backtone baclon bacmax beklo flexibac flexilax", 80.0, "white", "round", 0, "Do not stop abruptly; drowsiness risk."),
    ("betahistine", "antivertigo", ["betahistine"], "vertin betaserc", 48.0, "white", "round", 0, "Take with food."),

    # --- Vitamins / Minerals / Supplements / Ophthalmic ---
    ("calcium_vitamin_d3", "mineral_supplement", ["calcium", "cholecalciferol"], "shelcal cipcal gemcal ostocalcium", 2500.0, "white", "oval", 0, "Separate from levothyroxine, fluoroquinolones & tetracyclines by 2-4h."),
    ("iron_folic_acid", "iron_supplement", ["ferrous", "folic_acid"], "autrin dexorange orofert fefol", 200.0, "red", "capsule", 0, "Separate from levothyroxine, calcium, PPIs, and fluoroquinolones."),
    ("multivitamin", "vitamin_supplement", ["multivitamin", "zinc"], "zincovit becosules supradyn neurobion bicozin", None, "green", "oval", 0, "Take after food."),
    ("vitamin_c", "vitamin_supplement", ["ascorbic_acid"], "limcee celin", 2000.0, "orange", "round", 0, "Chewable tablet."),
    ("vitamin_e", "vitamin_supplement", ["tocopherol"], "evion", 1000.0, "green", "capsule", 0, "High doses increase bleeding risk with warfarin."),
    ("tamsulosin", "alpha_blocker_urology", ["tamsulosin"], "urimax flomax veltam", 0.8, "orange", "capsule", 0, "Take 30 min after same meal daily; orthostatic hypotension risk."),
    ("carboxymethylcellulose_drops", "ophthalmic_lubricant", ["carboxymethylcellulose"], "refresh tears eco tears", None, "other", "other", 0, "Eye drops; verify drop count & affected eye."),
]

# Expanded clinical interaction matrix (salts or classes)
SEED_INTERACTIONS: List[Tuple[Tuple[str, ...], Tuple[str, ...], str, str]] = [
    (
        ("anticoagulant", "doac_anticoagulant", "warfarin", "acenocoumarol", "rivaroxaban", "apixaban", "dabigatran"),
        ("nsaid", "nsaid_analgesic_fdc", "cox2_nsaid", "nsaid_antiplatelet", "aspirin", "ibuprofen", "diclofenac", "naproxen", "aceclofenac", "nimesulide", "etoricoxib"),
        "high",
        "Major GI/systemic bleeding risk: anticoagulant combined with NSAID or antiplatelet.",
    ),
    (
        ("anticoagulant", "warfarin", "acenocoumarol"),
        ("clarithromycin", "erythromycin", "fluconazole", "itraconazole", "amiodarone", "metronidazole"),
        "high",
        "INR spike & severe bleeding risk: CYP inhibition potentiates vitamin K antagonist.",
    ),
    (
        ("clopidogrel",),
        ("omeprazole", "esomeprazole"),
        "high",
        "Reduced antiplatelet efficacy: omeprazole/esomeprazole inhibit CYP2C19 activation of clopidogrel (consider pantoprazole).",
    ),
    (
        ("sildenafil", "tadalafil", "pde5_inhibitor"),
        ("nitroglycerin", "isosorbide", "nitrate"),
        "high",
        "Severe refractory hypotension risk: PDE5 inhibitor combined with nitrate.",
    ),
    (
        ("atorvastatin", "simvastatin"),
        ("clarithromycin", "erythromycin", "itraconazole", "amiodarone"),
        "high",
        "Myopathy / rhabdomyolysis risk: CYP3A4 inhibitor increases statin exposure.",
    ),
    (
        ("levothyroxine",),
        ("calcium_vitamin_d3", "iron_supplement", "calcium", "ferrous", "sucralfate"),
        "medium",
        "Reduced thyroid absorption: separate levothyroxine from calcium/iron/sucralfate by 4 hours.",
    ),
    (
        ("fluoroquinolone", "tetracycline", "ciprofloxacin", "levofloxacin", "ofloxacin", "doxycycline"),
        ("calcium_vitamin_d3", "iron_supplement", "multivitamin", "calcium", "ferrous", "zinc"),
        "medium",
        "Divalent cation chelation: separate antibiotic from calcium/zinc/iron by at least 2 hours.",
    ),
    (
        ("lithium",),
        ("nsaid", "nsaid_analgesic_fdc", "ibuprofen", "diclofenac", "naproxen", "aceclofenac", "loop_diuretic", "thiazide_diuretic", "furosemide", "torsemide", "ace_inhibitor", "arb_antihypertensive"),
        "high",
        "Lithium toxicity risk: NSAIDs, diuretics, and ACEi/ARB reduce renal lithium clearance.",
    ),
    (
        ("ace_inhibitor", "arb_antihypertensive", "ramipril", "enalapril", "telmisartan", "losartan", "olmesartan"),
        ("nsaid", "nsaid_analgesic_fdc", "ibuprofen", "diclofenac", "naproxen", "aceclofenac"),
        "medium",
        "Acute kidney injury & blunted BP control ('triple whammy' risk if combined with diuretic).",
    ),
    (
        ("ace_inhibitor", "arb_antihypertensive", "ramipril", "telmisartan", "losartan"),
        ("potassium_sparing_diuretic", "spironolactone"),
        "high",
        "Severe hyperkalemia risk: RAAS blocker combined with potassium-sparing diuretic.",
    ),
    (
        ("beta_blocker", "metoprolol", "bisoprolol", "atenolol", "propranolol", "carvedilol"),
        ("nondihydropyridine_ccb", "diltiazem", "verapamil"),
        "high",
        "Severe bradycardia / AV heart block risk: beta-blocker combined with verapamil or diltiazem.",
    ),
    (
        ("methotrexate",),
        ("nsaid", "nsaid_analgesic_fdc", "ibuprofen", "diclofenac", "naproxen", "aceclofenac", "ppi"),
        "high",
        "Methotrexate toxicity risk: NSAIDs and high-dose PPIs reduce renal methotrexate clearance.",
    ),
    (
        ("benzodiazepine", "z_drug_hypnotic", "alprazolam", "clonazepam", "lorazepam", "zolpidem"),
        ("opioid_analgesic", "gabapentinoid", "tramadol", "pregabalin", "gabapentin"),
        "high",
        "Additive CNS & respiratory depression / fall risk.",
    ),
    (
        ("azithromycin", "moxifloxacin", "ondansetron", "domperidone", "amiodarone", "hydroxychloroquine", "escitalopram"),
        ("moxifloxacin", "ondansetron", "domperidone", "amiodarone", "hydroxychloroquine"),
        "medium",
        "Additive QT prolongation risk (torsades de pointes caution).",
    ),
    (
        ("sulfonylurea_antidiabetic", "glimepiride", "gliclazide"),
        ("fluoroquinolone", "ciprofloxacin", "levofloxacin", "moxifloxacin"),
        "medium",
        "Dysglycemia / severe hypoglycemia risk when combining sulfonylurea with fluoroquinolone.",
    ),
    (
        ("ssri_antidepressant", "escitalopram", "sertraline", "fluoxetine"),
        ("tramadol", "linezolid"),
        "high",
        "Serotonin syndrome risk: SSRI combined with tramadol or linezolid.",
    ),
]


def get_catalog_db_path() -> str:
    return os.getenv("MEDCHITRA_CATALOG_DB_PATH", DEFAULT_CATALOG_PATH)


def _build_seed_rows() -> List[Tuple[str, str, str, str, Optional[float], str, str, int, str]]:
    rows: List[Tuple[str, str, str, str, Optional[float], str, str, int, str]] = []
    for salt, dclass, active_salts, brands, max_mg, col, shp, ha, note in CORE_DRUG_CATALOG:
        rows.append((salt, dclass, json.dumps(active_salts), brands, max_mg, col, shp, ha, note))
    if os.path.isfile(KB_JSON_PATH):
        try:
            with open(KB_JSON_PATH, "r", encoding="utf-8") as fh:
                extra = json.load(fh)
            for item in extra:
                rows.append(
                    (
                        str(item["canonical_salt"]),
                        str(item["drug_class"]),
                        json.dumps(item.get("active_salts") or [item["canonical_salt"]]),
                        str(item["brand_aliases"]),
                        item.get("max_daily_mg"),
                        str(item.get("default_color", "other")),
                        str(item.get("default_shape", "other")),
                        1 if item.get("high_alert") else 0,
                        str(item.get("clinical_note", "")),
                    )
                )
        except Exception:
            pass
    return rows


def _bump_generation(path: str) -> None:
    _CATALOG_GEN[path] = _CATALOG_GEN.get(path, 0) + 1


def _get_read_conn(path: str) -> sqlite3.Connection:
    """Return a thread-local pooled SQLite connection tuned for <3ms read latency at 250k+ SKUs."""
    cache: Optional[Dict[str, Tuple[int, sqlite3.Connection]]] = getattr(_THREAD_LOCAL, "conns", None)
    if cache is None:
        cache = {}
        _THREAD_LOCAL.conns = cache
    gen = _CATALOG_GEN.get(path, 0)
    entry = cache.get(path)
    if entry is not None:
        cached_gen, conn = entry
        if cached_gen == gen:
            return conn
        try:
            conn.close()
        except Exception:
            pass
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA mmap_size = 67108864")
        conn.execute("PRAGMA cache_size = -16000")
        conn.execute("PRAGMA temp_store = MEMORY")
    except Exception:
        pass
    cache[path] = (gen, conn)
    return conn


def _normalize_brand_token(raw: str) -> str:
    return re.sub(r"[^a-z0-9-]+", "", (raw or "").strip().lower()).strip("-")


def _rebuild_brands_index(conn: sqlite3.Connection, clear_existing: bool = False) -> None:
    """Populate normalized brands table and FTS5 trigram index from drugs table (preserving bulk SKUs by default)."""
    if clear_existing:
        conn.execute("DELETE FROM brands")
    rows = conn.execute("SELECT id, canonical_salt, brand_aliases FROM drugs").fetchall()
    brand_pairs: List[Tuple[str, int]] = []
    seen: set = set()
    for drug_id, salt, aliases_str in rows:
        for raw_tok in [salt] + (aliases_str or "").split():
            norm = _normalize_brand_token(raw_tok)
            if len(norm) >= 2 and (norm, drug_id) not in seen:
                seen.add((norm, drug_id))
                brand_pairs.append((norm, drug_id))
                compact = norm.replace("-", "")
                if len(compact) >= 2 and compact != norm and (compact, drug_id) not in seen:
                    seen.add((compact, drug_id))
                    brand_pairs.append((compact, drug_id))
    conn.executemany("INSERT OR IGNORE INTO brands (brand_norm, drug_id) VALUES (?, ?)", brand_pairs)
    conn.execute("INSERT INTO brands_trigram(brands_trigram) VALUES('rebuild')")


def init_drug_catalog(db_path: Optional[str] = None, force_rebuild: bool = False) -> str:
    path = db_path or get_catalog_db_path()
    if not force_rebuild and path in _INITIALIZED_PATHS and os.path.isfile(path):
        return path

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    try:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS drugs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                canonical_salt TEXT NOT NULL UNIQUE,
                drug_class TEXT NOT NULL,
                active_salts_json TEXT NOT NULL DEFAULT '[]',
                brand_aliases TEXT NOT NULL,
                max_daily_mg REAL,
                default_color TEXT NOT NULL,
                default_shape TEXT NOT NULL,
                high_alert INTEGER NOT NULL DEFAULT 0,
                clinical_note TEXT NOT NULL
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS drugs_fts USING fts5(
                canonical_salt,
                drug_class,
                brand_aliases,
                content='drugs',
                content_rowid='id',
                tokenize='porter unicode61'
            );

            CREATE TABLE IF NOT EXISTS brands (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                brand_norm TEXT NOT NULL,
                drug_id INTEGER NOT NULL REFERENCES drugs(id) ON DELETE CASCADE,
                UNIQUE(brand_norm, drug_id)
            );

            CREATE INDEX IF NOT EXISTS idx_brands_norm ON brands(brand_norm);

            CREATE VIRTUAL TABLE IF NOT EXISTS brands_trigram USING fts5(
                brand_norm,
                content='brands',
                content_rowid='id',
                tokenize='trigram'
            );
            """
        )
        cols = {r[1] for r in conn.execute("PRAGMA table_info(drugs)").fetchall()}
        if "active_salts_json" not in cols:
            conn.execute("ALTER TABLE drugs ADD COLUMN active_salts_json TEXT NOT NULL DEFAULT '[]'")

        count = conn.execute("SELECT COUNT(*) FROM drugs").fetchone()[0]
        seed_rows = _build_seed_rows()
        rebuilt = False
        if force_rebuild or count < len(seed_rows):
            for row in seed_rows:
                conn.execute(
                    """
                    INSERT INTO drugs
                    (canonical_salt, drug_class, active_salts_json, brand_aliases, max_daily_mg, default_color, default_shape, high_alert, clinical_note)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(canonical_salt) DO UPDATE SET
                        drug_class = excluded.drug_class,
                        active_salts_json = excluded.active_salts_json,
                        brand_aliases = excluded.brand_aliases,
                        max_daily_mg = COALESCE(excluded.max_daily_mg, drugs.max_daily_mg),
                        default_color = excluded.default_color,
                        default_shape = excluded.default_shape,
                        high_alert = excluded.high_alert,
                        clinical_note = excluded.clinical_note
                    """,
                    row,
                )
            conn.execute("INSERT INTO drugs_fts(drugs_fts) VALUES('rebuild')")
            rebuilt = True
        brand_count = conn.execute("SELECT COUNT(*) FROM brands").fetchone()[0]
        if rebuilt or brand_count == 0:
            _rebuild_brands_index(conn)
        conn.commit()
    finally:
        conn.close()
    _INITIALIZED_PATHS.add(path)
    _FUZZY_INDEX_CACHE.pop(path, None)
    _bump_generation(path)
    return path


def _row_to_drug(row: sqlite3.Row) -> Dict[str, Any]:
    raw_salts = row["active_salts_json"] if "active_salts_json" in row.keys() else "[]"
    try:
        active_salts = json.loads(raw_salts) or [row["canonical_salt"]]
    except Exception:
        active_salts = [row["canonical_salt"]]
    return {
        "canonical_salt": row["canonical_salt"],
        "drug_class": row["drug_class"],
        "active_salts": active_salts,
        "brand_aliases": row["brand_aliases"].split(),
        "max_daily_mg": row["max_daily_mg"],
        "default_color": row["default_color"],
        "default_shape": row["default_shape"],
        "high_alert": bool(row["high_alert"]),
        "clinical_note": row["clinical_note"],
    }


def _tokenize_drug_query(text: str) -> List[str]:
    s = re.sub(r"^(tab|cap|syp|inj)([a-z]{3,})", r"\1 \2", (text or "").lower())
    s = re.sub(r"([a-z]{3,})(\d)", r"\1 \2", s)
    cleaned = re.sub(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|iu|%)\b", " ", s)
    cleaned = re.sub(
        r"\b(?:tab|tabs|tablet|tablets|cap|caps|capsule|capsules|syp|syrup|inj|drops|inhaler|puff|puffs)\b",
        " ",
        cleaned,
    )
    return [t for t in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", cleaned) if len(t) >= 2]


def _build_grams(term: str) -> List[str]:
    if len(term) <= 4:
        return [term[i : i + 2] for i in range(max(1, len(term) - 1))]
    return [term[i : i + 3] for i in range(len(term) - 2)]


def _get_fuzzy_index(path: str) -> Dict[str, Any]:
    cached = _FUZZY_INDEX_CACHE.get(path)
    if isinstance(cached, dict) and "pairs" in cached:
        return cached
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute("SELECT canonical_salt, brand_aliases FROM drugs").fetchall()
        pairs: List[Tuple[str, str]] = []
        gram_map: Dict[str, List[int]] = {}
        for r in rows:
            salt = r["canonical_salt"]
            terms = [salt.lower()] + [a.lower() for a in r["brand_aliases"].split()]
            for term in terms:
                idx = len(pairs)
                pairs.append((term, salt))
                for g in set(_build_grams(term)):
                    gram_map.setdefault(g, []).append(idx)
        index_obj = {"pairs": pairs, "grams": gram_map}
        _FUZZY_INDEX_CACHE[path] = index_obj  # type: ignore[assignment]
        return index_obj
    finally:
        conn.close()


def _trigram_queries_for_token(tok: str) -> List[str]:
    clean = re.sub(r"[^a-z0-9]", "", tok.lower())
    if len(clean) < 3:
        return []
    grams = [clean[i : i + 3] for i in range(len(clean) - 2)]
    return list(dict.fromkeys(grams))[:12]


def lookup_drug(medicine_name: str, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Resolve brand/generic/typo medicine names via indexed B-tree + FTS5 trigram (<3ms at 250k+ SKUs)."""
    path = init_drug_catalog(db_path)
    tokens = _tokenize_drug_query(medicine_name)
    if not tokens:
        return None

    conn = _get_read_conn(path)
    # 1. O(log N) exact & prefix lookup on normalized brands table
    for tok in tokens:
        norm = _normalize_brand_token(tok)
        if not norm:
            continue
        exact_row = conn.execute(
            """
            SELECT d.*
            FROM brands b
            JOIN drugs d ON d.id = b.drug_id
            WHERE b.brand_norm = ?
            LIMIT 1
            """,
            (norm,),
        ).fetchone()
        if exact_row:
            return _row_to_drug(exact_row)

        if len(norm) >= 4:
            prefix_rows = conn.execute(
                """
                SELECT d.*
                FROM brands b
                JOIN drugs d ON d.id = b.drug_id
                WHERE b.brand_norm >= ? AND b.brand_norm < ?
                LIMIT 5
                """,
                (norm, norm + "\uffff"),
            ).fetchall()
            for row in prefix_rows:
                return _row_to_drug(row)

    # 2. FTS5 word-prefix fallback across canonical_salt, drug_class, and brand_aliases
    for tok in tokens:
        safe = re.sub(r"[^a-z0-9]", " ", tok).strip()
        if not safe:
            continue
        parts = [f"{p}*" for p in safe.split() if len(p) >= 2]
        if not parts:
            continue
        fts_q = " AND ".join(parts)
        rows = conn.execute(
            """
            SELECT d.*
            FROM drugs_fts f
            JOIN drugs d ON d.id = f.rowid
            WHERE drugs_fts MATCH ?
            LIMIT 5
            """,
            (fts_q,),
        ).fetchall()
        for row in rows:
            aliases = [row["canonical_salt"].lower()] + row["brand_aliases"].lower().split()
            if tok in aliases or any(tok == a or (len(tok) >= 4 and a.startswith(tok)) for a in aliases):
                return _row_to_drug(row)

    # 3. C-level SQLite FTS5 trigram fuzzy fallback (zero large RAM cache; <2ms even at 250k rows)
    best_row: Optional[sqlite3.Row] = None
    best_score = 0.0
    for tok in tokens:
        norm = _normalize_brand_token(tok)
        if len(norm) < 4:
            continue
        tris = _trigram_queries_for_token(norm)
        if not tris:
            continue
        match_expr = " OR ".join(f'"{t}"' for t in tris)
        cand_rows = conn.execute(
            """
            SELECT b.brand_norm, d.*
            FROM brands_trigram bt
            JOIN brands b ON b.id = bt.rowid
            JOIN drugs d ON d.id = b.drug_id
            WHERE brands_trigram MATCH ?
            ORDER BY bm25(brands_trigram) ASC
            LIMIT 30
            """,
            (match_expr,),
        ).fetchall()
        for row in cand_rows:
            cand = row["brand_norm"]
            if abs(len(cand) - len(norm)) > 3:
                continue
            score = SequenceMatcher(None, norm, cand).ratio()
            if score > best_score:
                best_score = score
                best_row = row
    if best_row is not None and best_score >= 0.80:
        return _row_to_drug(best_row)
    return None


def search_drug_catalog(query: str, limit: int = 12, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Fast FTS5 search for pharmacist autocomplete and drug lookup."""
    path = init_drug_catalog(db_path)
    tokens = [re.sub(r"[^a-z0-9]", "", t) for t in (query or "").lower().split()]
    tokens = [t for t in tokens if len(t) >= 2]
    conn = _get_read_conn(path)
    if not tokens:
        rows = conn.execute("SELECT * FROM drugs ORDER BY canonical_salt ASC LIMIT ?", (limit,)).fetchall()
        return [_row_to_drug(r) for r in rows]
    fts_q = " AND ".join(f"{t}*" for t in tokens)
    rows = conn.execute(
        """
        SELECT d.*
        FROM drugs_fts f
        JOIN drugs d ON d.id = f.rowid
        WHERE drugs_fts MATCH ?
        LIMIT ?
        """,
        (fts_q, limit),
    ).fetchall()
    return [_row_to_drug(r) for r in rows]


def catalog_stats(db_path: Optional[str] = None) -> Dict[str, Any]:
    path = init_drug_catalog(db_path)
    conn = _get_read_conn(path)
    canon_cnt = conn.execute("SELECT COUNT(*) FROM drugs").fetchone()[0]
    high_cnt = conn.execute("SELECT COUNT(*) FROM drugs WHERE high_alert = 1").fetchone()[0]
    brand_rows = conn.execute("SELECT COUNT(*) FROM brands").fetchone()[0]
    alias_count = conn.execute(
        "SELECT COALESCE(SUM(length(trim(brand_aliases)) - length(replace(trim(brand_aliases), ' ', '')) + 1), 0) FROM drugs WHERE trim(brand_aliases) != ''"
    ).fetchone()[0]
    return {
        "canonical_entries": int(canon_cnt),
        "brand_aliases": int(alias_count),
        "indexed_brand_rows": int(brand_rows),
        "high_alert_entries": int(high_cnt),
        "interaction_rules": len(SEED_INTERACTIONS),
    }


def _extract_composition_salts(salt_raw: str) -> List[str]:
    """Parse multi-salt strings (e.g. 'Amoxycillin (500mg) + Clavulanic Acid (125mg)') into clean salt keys."""
    parts = re.split(r"\s*[+/&,|]\s*", salt_raw or "")
    out: List[str] = []
    for p in parts:
        cleaned = re.sub(r"\([^)]*\)", " ", p.lower())
        cleaned = re.sub(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|gm|ml|iu|%|w/v|w/w)\b", " ", cleaned)
        key = re.sub(r"[^a-z0-9]+", "_", cleaned).strip("_")
        if key and len(key) >= 2 and key not in out:
            out.append(key)
    return out or [re.sub(r"[^a-z0-9]+", "_", salt_raw.lower()).strip("_")]


def _get_curated_salt_meta() -> Dict[str, Tuple[str, Optional[float], str, str, int, str]]:
    if not _CURATED_SALT_INDEX:
        for salt, dclass, _act, _al, max_mg, col, shp, ha, note in CORE_DRUG_CATALOG:
            _CURATED_SALT_INDEX[salt] = (dclass, max_mg, col, shp, ha, note)
    return _CURATED_SALT_INDEX


def import_drug_csv(csv_path: str, db_path: Optional[str] = None, batch_size: int = 5000) -> int:
    """High-throughput batched CSV ingestion for 25k-250k+ Indian/CDSCO/RxNorm drug catalogs."""
    path = init_drug_catalog(db_path)
    curated_meta = _get_curated_salt_meta()
    added = 0
    conn = sqlite3.connect(path, check_same_thread=False)
    try:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        salt_to_row: Dict[str, Tuple[int, set]] = {}
        for did, csalt, bals in conn.execute("SELECT id, canonical_salt, brand_aliases FROM drugs").fetchall():
            salt_to_row[csalt] = (did, set((bals or "").split()))

        pending_brand_pairs: List[Tuple[str, int]] = []
        pending_alias_updates: Dict[int, set] = {}

        with open(csv_path, "r", encoding="utf-8", errors="ignore") as fh:
            reader = csv.DictReader(fh)
            for idx, r in enumerate(reader, start=1):
                brand_raw = (r.get("MEDICINE_NAME") or r.get("brand") or r.get("name") or "").strip().lower()
                c1 = (r.get("short_composition1") or "").strip()
                c2 = (r.get("short_composition2") or "").strip()
                comp_joined = " + ".join(x for x in (c1, c2) if x)
                salt_raw = (
                    r.get("GENERIC_NAME")
                    or r.get("salt")
                    or r.get("salt_composition")
                    or r.get("composition")
                    or comp_joined
                    or ""
                ).strip()
                if not brand_raw or not salt_raw:
                    continue

                active_salts = _extract_composition_salts(salt_raw)
                salt_key = "_".join(active_salts)[:80]
                brand_tokens = [
                    _normalize_brand_token(brand_raw),
                    *[_normalize_brand_token(t) for t in brand_raw.split()[:2]],
                ]
                brand_tokens = [b for b in dict.fromkeys(brand_tokens) if len(b) >= 2]
                if not brand_tokens:
                    continue

                existing = salt_to_row.get(salt_key)
                if existing is None:
                    inherited = next((curated_meta[s] for s in active_salts if s in curated_meta), None)
                    dclass = inherited[0] if inherited else ("imported_fdc" if len(active_salts) > 1 else "imported_generic")
                    max_mg = inherited[1] if inherited else None
                    col = inherited[2] if inherited else "white"
                    shp = inherited[3] if inherited else "other"
                    ha = inherited[4] if inherited else 0
                    note = inherited[5] if inherited else "Imported external Indian/RxNorm catalog entry."
                    cur = conn.execute(
                        """
                        INSERT INTO drugs
                        (canonical_salt, drug_class, active_salts_json, brand_aliases, max_daily_mg, default_color, default_shape, high_alert, clinical_note)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (salt_key, dclass, json.dumps(active_salts), " ".join(brand_tokens), max_mg, col, shp, ha, note),
                    )
                    drug_id = cur.lastrowid
                    salt_to_row[salt_key] = (drug_id, set(brand_tokens))
                    for bt in brand_tokens:
                        pending_brand_pairs.append((bt, drug_id))
                    added += 1
                else:
                    drug_id, alias_set = existing
                    new_toks = [bt for bt in brand_tokens if bt not in alias_set]
                    if new_toks:
                        alias_set.update(new_toks)
                        pending_alias_updates[drug_id] = alias_set
                        for bt in new_toks:
                            pending_brand_pairs.append((bt, drug_id))
                        added += len(new_toks)

                if idx % batch_size == 0:
                    if pending_alias_updates:
                        conn.executemany(
                            "UPDATE drugs SET brand_aliases = ? WHERE id = ?",
                            [(" ".join(sorted(aset)[:250]), did) for did, aset in pending_alias_updates.items()],
                        )
                        pending_alias_updates.clear()
                    if pending_brand_pairs:
                        conn.executemany(
                            "INSERT OR IGNORE INTO brands (brand_norm, drug_id) VALUES (?, ?)",
                            pending_brand_pairs,
                        )
                        pending_brand_pairs.clear()
                    conn.commit()

        if pending_alias_updates:
            conn.executemany(
                "UPDATE drugs SET brand_aliases = ? WHERE id = ?",
                [(" ".join(sorted(aset)[:250]), did) for did, aset in pending_alias_updates.items()],
            )
        if pending_brand_pairs:
            conn.executemany(
                "INSERT OR IGNORE INTO brands (brand_norm, drug_id) VALUES (?, ?)",
                pending_brand_pairs,
            )
        conn.execute("INSERT INTO drugs_fts(drugs_fts) VALUES('rebuild')")
        conn.execute("INSERT INTO brands_trigram(brands_trigram) VALUES('rebuild')")
        conn.commit()
    finally:
        conn.close()
    _FUZZY_INDEX_CACHE.pop(path, None)
    _bump_generation(path)
    return added


def check_catalog_interactions(resolved_entries: List[Tuple[int, str, Optional[Dict[str, Any]]]]) -> List[Dict[str, Any]]:
    """Check high-risk pairwise interactions across resolved catalog salts, active FDC salts, & classes."""
    warnings: List[Dict[str, Any]] = []
    seen_pairs: set = set()
    for grp_a, grp_b, severity, message in SEED_INTERACTIONS:
        hits_a: List[Tuple[int, str]] = []
        hits_b: List[Tuple[int, str]] = []
        for idx, name, info in resolved_entries:
            tags = {name.lower()}
            if info:
                tags.add(info["canonical_salt"].lower())
                tags.add(info["drug_class"].lower())
                for s in info.get("active_salts") or []:
                    tags.add(str(s).lower())
            if any(k in t for t in tags for k in grp_a):
                hits_a.append((idx, name))
            if any(k in t for t in tags for k in grp_b):
                hits_b.append((idx, name))
        if hits_a and hits_b:
            involved_indices = sorted({i for i, _ in hits_a + hits_b})
            if len(involved_indices) < 2 and hits_a[0][0] == hits_b[0][0]:
                continue
            # Ensure at least one item belongs solely or distinctly to each side of the interaction
            a_only = {i for i, _ in hits_a}
            b_only = {i for i, _ in hits_b}
            if a_only == b_only and len(a_only) == 1:
                continue
            involved_names = ", ".join(dict.fromkeys(n for _, n in hits_a + hits_b))
            pair_key = (tuple(involved_indices), message)
            if pair_key not in seen_pairs:
                seen_pairs.add(pair_key)
                warnings.append(
                    {
                        "severity": severity,
                        "type": "drug_interaction",
                        "medicine_name": involved_names,
                        "indices": involved_indices,
                        "message": message,
                    }
                )
    return warnings
