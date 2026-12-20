CryoET_MTFit/
├── install.sh			# Installing script
├── source-env.sh		# Source script
├── requirements.txt	# Requirements
├── TODO.md			    # TO DO
├── README.md			
├── structure.md		# Source script
├── examples/			# Test example
│   └── CCDC146C_001_particles.star     # Template matching file
├── ChimeraX-MTFit/src/  # ChimeraX plugin; the only copy of the processing code
│   ├── mt_fit.py       # fit, clean, connect, predict, twist, sort, pipelines
│   └── utils/          # fit, clean, connect, predict, plot, sort, io, scoring
├── utils/
│   ├── __init__.py     # Redirects to ChimeraX-MTFit/src/utils
│   └── view.py      	# Visualize star file
└── scripts/
    ├── mt_fit.py       # Runs ChimeraX-MTFit/src/mt_fit.py
    ├── view_star_.py   # CLI wrapper to visualize star file
    ├── visualize_star_angles.py   # Visualize angles from star file
    ├── combine_mtstar2relionwarp.py   # Combine star files to a single file
    ├── add_id_to_warpstar.py   # Add rlnHelicalTubeID, rlnCiliaGroup, rlnRandomSubset to warpstar
    ├── batch_mt_fit.sh   # Batch script for mt_fit.py pipeline
    ├── batch_sort.sh   # Batch script for mt_fit.py sorting
    └── mtfitchimerax.py     # ChimeraX interface of mt_fit.py pipeline only