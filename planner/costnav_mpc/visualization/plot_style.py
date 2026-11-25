"""CostNav plotting style independent of other planners."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties,fontManager

def configure():
    """配置 matplotlib 字体、尺寸和全局样式。"""
    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.exists():
        fontManager.addfont(str(font))
        plt.rcParams["font.family"] = FontProperties(fname=str(font)).get_name()
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "savefig.facecolor": "white",
            "svg.fonttype": "path",
        }
    )
