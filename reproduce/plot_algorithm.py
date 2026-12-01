"""Draw the original algorithm in its audited execution order."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,required=True)
out=parser.parse_args().output
out.mkdir(parents=True,exist_ok=True)
fig,ax=plt.subplots(figsize=(10,3.5));ax.set_xlim(0,10);ax.set_ylim(0,3.5);ax.axis('off')
def box(x,y,w,h,title,body,face='#F3F5F6'):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04',linewidth=1,edgecolor='#475569',facecolor=face))
 ax.text(x+w/2,y+h*.71,title,ha='center',va='center',fontsize=9,fontweight='bold')
 ax.text(x+w/2,y+h*.30,body,ha='center',va='center',fontsize=8)
def arrow(a,b,**kw):ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',color='#475569',lw=1.2,**kw))
box(.1,2.7,1.7,.65,'Base Adam','Initial basis and points')
ax.text(2.1,3.03,'Refinement cycle  c = 0, 1, 2',fontsize=10,fontweight='bold',color='#334155')
for x,title,body in [(.1,'Residual diagnosis','Auxiliary residuals\nGini: monitoring only'),(2.1,'Grid refinement','c = 0,1: targeted input\nc = 2: uniform all layers'),(4.1,'RAR-D augmentation','Add residual-weighted\ncollocation points'),(6.1,'Probe training','Use 30% of the\nphase Adam steps'),(8.1,'Reference-error gate','Gain ≥ 10%: finish phase\nOtherwise: defer remainder')]:
 box(x,1.52,1.72,.85,title,body, '#EEF3F7')
arrow((.95,2.7),(.95,2.37))
for x in [.1,2.1,4.1,6.1]:arrow((x+1.72,1.95),(x+2,1.95))
# The loop acts after the gate and repeats diagnosis only for the next cycle.
ax.plot([8.96,8.96,.95,.95],[1.52,1.12,1.12,1.42],color='#64748B',lw=1,linestyle='--')
arrow((.95,1.12),(.95,1.52))
ax.text(4.8,1.22,'If c < 2, continue to the next cycle',ha='center',fontsize=8,color='#475569')
box(2.1,.12,3.3,.68,'Execute every deferred Adam step','After all three refinement cycles', '#F2F0F8')
box(6.1,.12,2.6,.68,'Final L-BFGS polish','Frozen collocation set')
# The completed-cycle branch executes deferred work before final polishing.
arrow((3.75,1.12),(3.75,.80));ax.text(3.84,.91,'after c = 2',fontsize=7.5,ha='left')
arrow((5.44,.46),(6.06,.46))
fig.tight_layout(pad=.3)
fig.savefig(out/'fig_algorithm.pdf',metadata={'Author':'','Title':'RA-PIKAN execution order'})
fig.savefig(out/'fig_algorithm.png',dpi=160)
print('Wrote fig_algorithm.pdf')
