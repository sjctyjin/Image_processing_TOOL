import sys
from pathlib import Path

if __name__ == "__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--verify-gpu":
        import json, traceback
        report=Path(sys.argv[2])
        try:
            import torch
            import numpy as np
            from advanced_processing import backend_status
            from image_processing_review_ui import ProcessingParams,apply_processing
            out=apply_processing(np.zeros((64,64,3),np.uint8),ProcessingParams(mode="Feature Stack"))
            assert backend_status()=="GPU CUDA" and out.shape==(64,64,3)
            report.write_text(json.dumps({"backend":backend_status(),"gpu":torch.cuda.get_device_name(0),"torch":torch.__version__}),encoding="utf-8")
        except Exception:
            report.write_text(traceback.format_exc(),encoding="utf-8")
            sys.exit(1)
    else:
        from image_processing_review_ui import main
        sys.exit(main())
