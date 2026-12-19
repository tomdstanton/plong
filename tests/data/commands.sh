cat plsdb_summary.csv | rg "Klebsiella_pneumoniae"  | rg "incN__MLST" | rg "circular" | cut -f1 -d',' > accessions.txt
epost -db nuccore -input accessions.txt | efetch -format fasta > sequences.fasta