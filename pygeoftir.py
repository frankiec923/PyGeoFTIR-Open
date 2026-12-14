"""FTIR reflectance mapping with the USGS, IRIS, Mendeley Data and CSIRO MIR SRL 1.0 reference libraries.

Run PyGeoFTIR.ipynb for the editable settings and the five-section workflow.
Mercurio et al. data: doi:10.17632/fpdvs2hh2t.1. IRIS: https://iris.uni-muenster.de/.
Embedded NIC4 coordinate arrays reproduce the USGS wavelength and wavenumber grids (doi:10.5066/F7RR1WDJ).
"""
from pathlib import Path, PurePosixPath
from dataclasses import dataclass, asdict, replace
from collections import Counter, defaultdict
from functools import lru_cache
import base64, contextlib, hashlib, io, json, math, os, re, sqlite3, struct, tempfile, time, zipfile, zlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.signal import savgol_filter
from tqdm import tqdm
from threadpoolctl import threadpool_limits

SOFTWARE_VERSION = "1.0.0-open"
MATCH_THRESHOLD = 0.90

SCORE_ENGINE_ID = "four-source-ftir-score-v1"
NIC4_RESOLUTION_CM = 4.0
MODULE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
BACKGROUND_PATTERN = r"(?:bkg|background|backgrounds|bg)[ _-]*\d*$"
Y_UNITS = {11: "Reflectance (stored units)", 16: "%Transmittance (stored SPA label)",
           17: "Absorbance", 21: "Reflectance (stored units)"}

# Original public USGS axis files, compressed without altering their values.
_EMBEDDED_AXES = {'wavelength': {'filename': 'splib07a_Wavelengths_NIC4_Nicolet_1.12-216microns.txt', 'sha256': '8d4cd0b374897337958457d678abc89672c3397558594884463c26fdbab0de68', 'data': 'c-mdPxsI*NmYwGl&^uh8&_VPK0a>)<lp#lUsdzyaP^=PI1fQQ{L}u<azC1Y29{I26V|Fo{zy16F|1bai|CRlZfBS#_{!jn*KmN=AHO_zf+yDEI|LgDn^7nuJumAJE{rlhk;s5^6<8S})&;Rsq|MK_$`M3I4ZU1Mh>%af=KmCt?``3T}KmNl*+FWJ*{Xdpcet=W@PN0{uE`WAR1u%P`0QTM`fl*pH0NNS@z$~W&*t0bN_bvd_%>o!_U>tL|gKp>D9kX4n9?WHp)iC|F%jQq6I!<6$wF+R2Utg@lHumiu-JZG+hJMrpmhh}~(Z;!TqL*7&MWc6=jRm@Eb^_<3(O&A92SC5rhF(@b8^AdeUsU~n0rbtE)TONfaCXB_TCJBrUs&YcRvj3+R;cClwZi320DWRTdS7K00B2%f`lzMii_ypB7dle|fDR!hH_OFV>bmIo1DLmBa`TJ=V3osem&S@l*F2kFoW3xyUCu<eyK6E4)Gxm{9XCpS>R<v;8yLs&*a4^w4D9}HLze->pkK9tf!))wrlXVtVxZ;fAUUIGJr01wgR8AQmw>k$z`U&kIHRM{rXz-Nv_2LZ70toT9_`GMvmH98xMD-+bf8;p|3VvD<%^MyT5*Dge$y|2RoTWk>!RCP8}99xeGdYw;n0azoQk<Dt>FTo{jUJlsQlvmTEblisP@>R^Z3bLlZ(7><<1>VmcXbN3v@(J(95|E97y;4G<<P~ZU_LaAf|usz@eMsdyRnBtN_>|I{@y&^tCMw$6<QD{9^NZOcBq9Uep8!)-)1+u@|`d6fal{KqHZ!eKrtSofqE9Im+k+dSNeP&P_lk3P14*p%)E=3pD4iZbd$D_~#NC#{#WB?*OpsCUEvdx85hTvAa$P0G&CEV~f<`3mr>tgD4?xrDh@)1mF%3N0Fq`2}oqYM%~SeJn!W-U8RlM0L%gbZAs`UIWVnY`vr&=5YTon0H>53$7*G<Tgj4@U(D0cs01OLpe1Svb|OZ|tG>FHgI}Bj*+CR&fE7p<tvHsF0yp+{4Kt|(bjK!sqN5BBv~*%F0c``uv2?MqVw%asdMt^K=ysRRHPxNOv0OT~I8r)s71wl$iQ~X5b9v16tO9XE6lrr`u4NJc{eqiHT3sBNXcDC0UFxj_L=6sr-AVy)4{pPjUT`jeS<&sTdt(XJ<N(FpQgIFe-E9Jr9WYXzLQoiePw`xOMh9CHwV)`u#RnH=E2fQo*;2f4PQ{KFII?u4jw7|_xS%jwR0-Te_qsz(*sJ~eiMZ=Pw>lsopVICwj`r4cA#Cn#0TqCzk8zwzKBrykU^r453Z&01d5sGs_6xGLuh=IBcBP7D8zM<O>r!_sj+Cg{0m;#InGgd{m866(EYzY6U-kt+(napv5#htJJWVu*U+j*3IpUpr18DmfFbCV{QY-;zy$*&xq->xKaTBmciQ)xp?MU9hNj_5wZv~)xiEc&ua0<n+CzO%1B!Qp}tp?7APQwPn5m6u9m%S)ENCTi`AX#)m8b2Bq=&1-D+3V4v1ErIkNbX_z73@{NxHwW;z=czI)d#x0<=4<HIbd%k;VxXDTL;y*EAn{wlS@K>ZSKKO+9WZ!X6hJeFB_WpwRVEZiQj@*TwjJ<u{(TI0gTDnj?F`-dtAl=ppoGxbCOv|Y3vXbuVfakx+DScTd}AKrX_*Cg8^HVf^sHh|8S8->R^Ytr|?)xd97R^U57>Bkm1~0sU%9VXdnh+wuRkZ_wxb7I3)%Z0JA3z5+Le;FKjU((09^80TO&R0G*JLKx>d41n9b;TZsV+KqpNW&>P1gVI%2>fCDpwc)A5Y00V4ZfEYanrZd*jhRzsgD;m`?xnG*a6KDs%Sfg<0V)C4vB_oV<OF1Jjq2UNPwO}r%Ky(uDd!s~92S$2sXScW2q=hzRh`|8Z2Mbh1$MVn#=+G+#EFK4)sESpuRX6nlP!j|slH^>f_Kw|3Z{Saw_W{89)l0W50AN5q6|liPn~h2hLm#~^^fDGSoMy`fN2=RWu!K?*urJaQM?o*r&L*aBoo51=za}S1DtSW_gXR^J=r|iTN+KJVP~;T{SHeTB7}%kyQ@}YLjhY2vq<28QZ>FC~`9&-!jtc1Y@QVeO)O?gvx@bBv2ZzoZbI_>d;03_+p#bRI?AD~NVjN98IWLf?$;ISaA1CcF%?}~T#hS!bQYk5bvk{PX%Aed{3p71=02A7)07<!+oXy8*R7d|}2}P2A0e5lw(uxX3DqVvE6Sd$H9zQ1m7_}4Fg$v{d2@G8l2@YMmljNdFM@l82*>IK0s$Z}mvIvlBg)c<NlB-**>R_IJvj8hFPhWZGx)~pSq6JIqh5*Th0Q`7T0d!bu1T3DQ-tWRG^jkv1IHW|U(ECm$wzAJUxE^zKHfjYJbJ1Y{p_h8wxX8AkVI1p{CU<Gxn}EiJRhO2?^*DSx5g@9Ck=kH}M$i4VgttKj6rkCmTc4opc9dV_bCkh*J8U1zUWQ0CrmvGeQ+pNgOLQ8dj*ygwt+WMz&Mn$_?}7>RikBh*ejEU>$@fL~`b4*qlOWU#O%{7QOoPyi6k>KeCj@u_r{PEq8w}Cyl1Phg*KXJ-Ek?tE8Ip0h$dVL(ec|0s;Iv=eo?pV1ST@YqBDj?@j1B*lz~%y3lEjgk`Zt)kXlDnrnB|h>Oh1#OQOOF}>?vJ5Ussy-P8^u&t-?>*hV4T7o|q|q;#biNU@g$oDUvfVbdelv!!v#2CldJwCa0r+@DqK)fr+exp3Wt5iuG8X<a3&5;U|){27yjxWZFc4>F-<lg$@iPl&J#)$#F{R;oeFW2Pd3TaJescPta4zjd;Nm&?#E4vNp)Ydg6Ejx=@qAykNkqik$+mG=-n&P=T<mb{gg);gk188c|;aHjkxMAkg*Y7t9MlTZeJzN`b#D-BQTfYf9)vFIqrwv9%gZzXBvGq1z=11wYx9(w4aGgkrU%-g6sH+5CxEQo~mIVHK0J0S!MfIpr6t;fncS<2Z;EjzvH>W&u#YIgV|y7+=%@XAS|jRV1LjXD?<sXhZZCf{||6#9V9&U;JWioS@xxDsxTuP$Lz9jxHKC2f|OLnGk?EAs6m>Hcp{7@+<-p(9njo2Cn)RE5KZI)N$5rUdBn@Iv<08L=plLdNI;l8n~(5gC@U_>@We`1;!`s?W7Zy?RfC*5pWNLnq%)C{KPMG9l#~i5^aQQf&l4v7>9@jwm~-z&I=wU39Qy<-~vfYScSmY&<T(DJcODvYXw`AP)Lp}%?y59I@Wwx7SJ#3A37}sN|82>QjSf~xN~QV#-I&bu>qW3egTUFR_jN(Q0nf2`exe(Sfj~2wm~PVg9hpQ2|_PrmYRiH;F{h#sfk}dALPKqZ5A{fo5r!XwkKovb&VTV>`Gs${6d!uz$mmkh`TlrwmUZbawN|cN+@^Q?Fhhz|5%gSNx}KPhhzYv>}W$;1H@v9g}k>{$AKf&aR7y}(H2{&OA2QW`{*t9avSNG?s<hcdc{4Ge0JM{b4~jbKNf%sTd<U9+a>@=yh5XX=)g}JMJEB0`|uOphdlfuK-x+C#LlD_zySl6XkOvBW$hl1TmsHm=vE&L{6sQvYV-ZQ`Qayv&n*H5-uMKFJe~y1U-6So%cg(>hY(Q$`^N#WKNNs{*{HN?PX7+LY6#eHC)5G63lV@ZvA0ztOO|BIAKb+RjFEbj08J)$zdqA0fB_qu00~nVN4F0ifC29?yN-ewbi3_s0t0R*0`!wSQX*q;;T51>FpeoMj-RYru<CXZ!GWm~3{zm0bW$r$kl*t+R&3i7BY{(S=R{v;!%uu&Fm&yH#}{`%k+4njCSC7-#7W^>fW2D)oRYl3-nVeA?$$FG+VGn<dTI7t12FK?EI`5nexgOhnzl}PtlQjk0Sql7eq!da0f@e0a?_8R04ClE1sqtdyDh)CV$E+UXmm-+!HVq$??C}`ar$-!18_W601{vefD6k+7dzeD7g2t$*u8L@?;^PuSKSWWDJgZ+i)1I=*AfHMK9R!o_qYf^TpW!y`_CmHLXM&9zuoZ@iJA+5)JUwlh{LaLhZThcrs&B9Krzt9jtyqf#XGrTR!;E~5qi*54HOpEZbN3p(DyG6)DL}~o~QXn8#+-qr*^ytue9BA5Rd?t-FkU&Jw~Cq!(Im~W!yfhxe@>!b^zXNw4u$$u^bXlQ`+joJQ+XHSV6W%ml}zm40>aCKi}fMSO);v8k0U~0tP}6?9~SU^=`G2>#-QSBEbIY3GCK?0csT^mAb}8wUH@X3ecUyY|n+UtJ}ShOK30P+y*;D-~vg4ffg-bQ(~Kb&c_#Z;JH?SczAXz_JeoAZbxCZVKRkY%r5YgK38h<0;D;hjbVBTK%zE*dpKL|6Si`SzCw1Gb`iiA(&uo3=GusV5iOAXF#zyUSb#mZ5;%3^XlpUZUZ?gA=X6Rd>R9A!k6ZwELNKzA9)4nLAU4YWxR4B%LoW&di9tD+<@fsuU~ns!O#o=rQp^SL>%OdhU{ezH6vwRqJXQdAfqpnD30t|mw-|@^mLpxF7X&uk3H!1O8oJ#BkD#_nP0+$+(<iz;jvxb|tB!3jhsGCo!7SHzDfJQ%GdKVwDdvhvk}TjrR#nsPAb^I<ZjbLtV8X9Yz$KsC7C0^dTVWHBwhtjs^krxCf;}ciYMx?*6)|T5L_je)Q%|(vclHiI7Zu}Jmxpd|E5QKP0)gFj>%>naNrLoQupU@3JF1|KJ4ipIyRY;_=*L!;17Pur9Y=Fy8^=*+1UB9*Y)poitAGKMtAGQ$RJVIBHv6|DsO9L2eL1%4V(4Op(D?jl3}SHn5JW(NBL=oAB4h+i3cczRu7KTs<sfX@mWE6C6kzn?z&6bG@QG6-sTQt>R3Z>1Q37hfw={B~Yx`*ha5wJUb@1N;u*od0ovbc^frn)Q2acc;lf;2LfJwpV`Z*3mw{(Sp4cfLOIQ|lgMJw>y^dj!CKzG@R2*A8xo+9FKdDs1t^i%+B_<x8U7c#zk1|o$892l4_;v$-~+dqWes>vi5qxdQ90HD*6$Qm6}1WW`72{?#uk?7?>J^%~4=_odc;R|icK^vk|2fd6s`I9k!H7dO`cTOr%hm)QFsV4xIeeeKSmIiRz!WZ_;z&Q52g<o7qY>uXcnjm2J)IEj`RfWLBdxL-j8Z<1^Bry=M;3%v!S`hatV6=vx_|a=6V7IgZz^}jnE+VI;nRKXc!)~w@BUL{eUr6EU80nCB3czpi_=$tg(C9BIN5H@<pn%gFCa0al`H*x9W4T?g&&1^HDvEJDzxf2NBN+kAe)z?0$xep7_7;I%k~j`~f~F`r>@1mNT)=^?Z`cQqU-%U`cmKI|;U|8a#yG?+Ia2r20W8Fc4|{V|^rB1I3D8_B1-R~{mX7KJaUAc77u{~DFc_G91#^)lj1SywKlk$|HV|Q8BGDY_-5}%A%xg`-$S<#D@r#RCz~L906cp_Rd(-MPY(d1Gvl%XVrGNwH1+lEg&9<i-yB!Rg5HJwRG^|%w0JA}%8P-HOxn(DK00UlG_HBR^ERolf0k9C`Jw%Zp2ngUS@vyf#yZxmT4l{M^oVeCV*+Ibg4KOxRQeuO5x^3z3AM?8zk`p*l#Q+JmhZ#1?dkJEo6`Bnr6%R`NMSzxL0bsnk{%#v9fQ865jjBL!_TKM`Mr~olNOyy5DPZAET*D|x3Ls!0f_s=~gIo;VeB4_d4!kCa?pJuY3z#r>2=KdT0=2_t;3G)pY0oZfrB3$bPpo+65>5xgb^sgN>(DM8$PUv1`~)Okp_e%jX5s+Nip`#@k>qG6p_|$_439bj2A&0nUB5t3rieDbkf6XeZh^0p0O>0jy2N+fxm6fdB0zdWo)1X@Jp4;MI&BvMs00iV^@F`#I)vCttp<WO>`4k&Vx4SBtQ)|X>{gTxtL|vILx8ymq-RKYx&S5=tLK7+Yr3`#f&ir8VH~F(Eb?+>AAWL6<s$!bo^(v>z`@;qoW1}SJgRi@3m!qoesL85ZilF_TZa#ti36e*hb1}?`t2+$Ia24H*aQYCzc}`SxUrvk6u^f4R5Ynl_;&ahgv~8cfs@-E5mW*WT+Qtr)1j{H^NUFDtHX{qB#m(#*Zv&=oWgu40`|g<l1>emBB$Metxt@Tj<FUCCb+sCh9Hm}KT%Zx8~(V?<uO6&j+1HtkO&8kY^@R^zKz&meD=b@fwA|`!Q^)B>~>G292(Er2S2eZ6V}6m0D8F%4pagbY+FMY3a<CVt~^+v>!|qb*8Zs2DDNzY^mRPP0HAA#MtkizLAOtYWerFCLm9DO4uqQPb;nP9J<#nGQ^!c9ia><B(&e%H_PS~K!q;*GIPmx%&&dV@JDb~JheX`D`=UobfDTlFOy~C)cy~;@(B$+b7<5?SY-7M1pNPEUt^kOKj|6&w8fg_8T+GivV4kx`a@ZKDuFycElkC+`Jcw<wN&s7q0KR(7;`1^A3|L469N15t;jJ&MhxZ9TxsI3vVCon^)hc5yRRaAlKnDUpaU!P*KzBbUS6hSFBVgn4alY`u1HcBd1b&5fO<M%m%exN=_+g9y-z%qx2VSeE^L_9qyTXz;o#5f(iz5jR<2VCpB?Mf&oJ}#)!!LA$@*+<M@upTVZM4Q#I*c>vhlP)dGiG1(q^ANVTxjgQjWh~Va#KllR=`0x<&*}5px)_3f;j7T2*FmiY4Iw7=V}jN4tBfjf17|^;L*lDJW@?7xG@fM3yf3(+$FH_I_s27P*w#jnAE172`7OG)1H8f$faqgnodAM4ch1(o^ApplHez!K~kE2M^9mMcHfu^V8SDFI>dY8CyVjO0`6Q`k1dtA0Fa)5FZ@o1xkv#7wUj0fi=rPnE{>(G!zmd!%~8b?+D?gXZS2GO7!LZ+ZpSa@H~|;>iyc?sf9e=Lyx=+O#z~$nU=ISmsA%J9X9+lP8be<bX##cfnE+J4B(o5cgXzY3IFa9STCJW~4?k<5jeC#^O4@GYikZQH6FOfVdNFlOzCW!+<9zsPV=lTuq*6MUoo)C%0lf^mXwEkoeBmRr0UV@pa$13oMV2he-JiR`DNVrcY(uhjicanX1`%hK#KZD*+6l~Ml>$56bf`7f!}9zuU_kK}a2JFcXSD)RS~}X`$jcs6_=%>5RbRuNjQ}<rsHXIrg$uMMwRxTNhL<7%3)<^kcH}}Yo9PSuwt^f)(=GuQ)4#MRPUnZk7rQVj&Grzu&I-6QEv)uUM=146B?j4HoAaSj=ReJ%Z%1`*00%klricY8-5$T_y42apaX6wbXY1E{2m%g(z%|{QiJqpNfC-%XYsC)V_?$=&0S^KutbvYrN9tAq6BdD~orJ1kLl$0mr~SDrzHrPHdU2>h&Q?slgPr)H9mK#1L)eQZ4@p}4NbX_X6pF-gGOY>Vz|(#nXCx~CHqs?edl!NgNWw!5-qf~{y&ehD5NRD%0$J)7zIac+`Qaj8CxXj?IqL`{wrih7d||&}v|+<0x*c`=0v5~+^E#Rq0~4LXS+{-%a^VMV5LhuaB)WDGC$baj`+^u6r+Qsbz3wgWx3s4hRN`ggkk8k4Ac47b73r=?Ed@+aspTxAIk}fXq@WEaMJNC!y!9n~i5K7t=`RBV^Sc;&G1ta8JUxumc@rmqi^teietBgHxQC7E!fXu8&XYBP%e))QUIxitEv~^VXZL=#VaqRism{uTFPv!*jkb$tFz3F#c`OCo%W;ffD^|UxXk$(=oaInB?2FR~H2h>2WTIG33z%;O>*aRY0O+*1oRN%e+zC-qWWL}TY&knpD&BT4#51}8`oKH-cw;@Bsst<6UVIAxhA}!$wy@E`#1jr_hU3yQS;ORB?r^lR76bvQ-4!-i0SlVAT_ur{dpSBVuljO$T#^gtS!}pbep*WVx&V8UCr}-L4Pe7t-)T4ymn7gIE_zvgOMYu+(vz+`q8l3U>c8F_?Dh%!$Ff%vZdBI~Qh8s`HxiSxj$8m-5PD02aMQAL>17)t?8#r&^Y&=~ByMLL4j96Xa$0YY;Nf@|0t+@JOQU$KcR)L`0y=~2<-i8hzpmkW1sA}EF6Pn$@W>Q!;KwE*m|2Ph9OO}4ww7P~<S-kbC^AF31zh;TEz^A*7+c-29yVPS{6y3M$I>tH9Y5(6Hdp}*`7PHRG-cWHNA96LfYD9BMxH#~Vh2wH__c(Vi$Q|tFPni4o$%XQmW<e_L+%JLqTTT_FopXyZentx^mvPQ_JRibv1|(l;CL`J>XbTYV>CF(EFX}IZf);D8xl4#x#ct)=vKP`VM6j6GS})K1<p@Sd51`0HBmN)ZbN^b_5I7rB4FKoezHS1!l9fWV_~D5$rrNJcBFVt-<ywd?9PNS%R~ytVcW2eUPNH9>bAJ1Xf0qt_Ymt4*=_(fOloVNUxZ#auz)4$T$4A5Ad`-X?jxFXIpiNF=s3C~SKZFWxY@^!89CeI=r6R<H&TWy=P>6_>}QcXXTK%LA9e@n7^%r4=CbL8_0q9p`jXC&<;)=i18b^l`|AslXq@D0xp)F_wwDCzfbBxSg`c#z+$4qZZGns{{iU)EJMt9(yQSu78v^-@vzv10tK%un-nis1*Xg1$Qt8Avr;>s3#A)GtVWaM)3-5L&lO%ltoMbowNxchSSe8T^PC5fX*EWsz+rlWj9gN}>u%Q!ftN;1Hy<GrgqEU100l+y^6W9|cd6!cgdl9clabw%HC*@OTD6dHiceUH^1fc!Tkvern($j55kVdy{DKM$j_S<YnqmGh5qqZL}02fidyZTWBy*LE|+E@$EE%qgZ;m%|YZ?6tafh@IuCyCsSSWel}Dc)hD7a(;VK&?obDqthQ!ETK&ygs#f&fhODUhclDM<un~b_7itw3{E(2vFSE&56?R#bUB-r^|uLvz?fwqK&f<$>l(u!Uei~v)Im(kc`h+uAt#;2fYsf(g<<IdSiYmOO^=SGOO$bUpNls0=URDV3$_7iSKT!%K)%pEZ_F5-WZr9mWyr=ok^WZe_>7SJej(f9d|k|;V86y?%@dc4&XvEa9|VM=eCuAB=mM67?_JQ>0wQWJuh;_bOyoIx1Eo%Q5LOIYuxr+!hx}K4^H7Y11_4|H~nJhqR7cSop=$Fqn~tO58Ct9R041jVrJVg0xv|6nTK`T0})heT5l=<E;55zwt{cZeh&`#!Xg>~okQIHxi56WZF?%#)ON~?pSZF>4&BazsWv?sFIn`~$wqvG<Cc(0&bbNUYVMi{b)yZ(3<1!A0ykarccVI$*h)X>abQkA20&W{>aY%z@VGu5d^TUi-NG05LZaVJKMtxbHiq1TmU-d3Aqlwi;BM#CK^smyn%!>4FI)f{`C!FbJL*Sm?G*W(76b;f?XV<}t-XIyx~&^U;1;;w+PaS5jeSZZxp1l%ka52^U`<b}c+}YrRlvYb@2IEcC`MS}G|-8-g6--I5GMR!1z|#BGGa8HkF0e9I+$qmw8^16<_^FeNGRlTAMmEM17gG7fAMo00Lz<b+!GZYb*~$2(gF^=p<H+YMyCBc6_kL5G#fTTA<^}A6#$5m*EMwjoQm);+pO`%x1F#*nT0bl!^(186C%fPoTp{ri&uRifyQcC4su1lt>f6@d_1rz5W#`R;T{`}I#LDQTBt!A(mp17F+~M%8q%=5v%k=WE2HIXU05;M{IQuXIgpcXz;Gv`Rp85VT&^?kizRP7fxp5mDW2;NP6({W9yJ%;PXC{Pi88*}1@2MD$~}K_I#SylmjK~Nb?VTqJ*rY1Juah=+`~&elQ*2^8Zr}rpC1$G104Cd?pH-GW8)cJ*J(gPai}2DS_u$?$?3n8j|3d)nSkrPpj*4WqFbw;*+wrDZUxdSn3d-^OAXGL-TU(rih5R96^@H$;zl{mNE&yJt99a5Iwu4++l3V`8r^;w1F-R^a~zM&x#&1d{KRPkavYLq;D72cVVLCYSq$0X*ar)<9gR_XuhvgPFOH8J07S@hO^2=N_{nN8cQ|1glrwvBAl$`9eZ=AT1$=NE4&KO-PUmp101gZhVsitwtz%~&tf?!;Ec~Q1je;{pb#^;89_)@(Mp#F6;wpqIKlmP8LPxh?qoyTmjPzK7Pv8z1X7pFqzjdxk<WoA5ieXZ7@msujpJxe2qYi4t7Y=kKaA1~m4G}zWYo{xM6$Bha4V-1|13wV~#YQ>9P6`4?>;>gJosAu~EhqSg!ToGkpUg%r(p3VIQPAkGv@{YU8w&Lt`<JEiZj&PktVQ~bf!QSy-AZ)AZP+%T9sp8r@srE^xX0PpaQE$ml+u=fUkvB?Z3$m=rXKK`!^8bJmpE8~uhha%oD>n`&;oL#w$<Q^ePE|MZUo1{$xIJ=xvuCCfaFMy!*2ChLT?l1Vs64V`mgo4qoP#Hu_F%-zm1gX65zC(cuNv+Hh*GeG|z|YZKWP1;36H2%Ud81s~ACtervfIqLYA)SioDH5ClMHzCIh*kw@S<u|S^W>-VXHUZ(4ICEy%8Xk&Lcrs$fN!MPmfW4rd%$2jV*R~{$oKpf7kuGTsdaB&g>7uHdiqC|RNS4Kl<xvObi{$y^r71-{LHw&jrfk1Ly!wi$F&gzAs>(r&)!Ostn*9Gv!>N*HM3EQ<ymlx>zc^|z<iAFuo7fIX!IN}4{`lT7bV(g0V4=R5NxX9||oU@HTxlEEEU8TTV&dLk;{<SkYCMWLOa2$GbxL^WK^^|M+>RaF^PC0Y|96V0jeGCt&w>uaRjY=%6_=zYRwo*zI62sdXf)`CczTlzVk38^|lt$>n?g{Aci@-tj<SUey!h{6{)UEbQG)j?PhjFIb<mAZ6hvHl~;6MT{(wsXq5IIEdi!#ba#j)`oCBPwv3Ao4szUWMSB!bIKN2b6?yXqQ$U<KDY0nXU8?E*j9tR8mfVHuw5d~6^F&c>F!(kT*Q{PSBia@t?JGNp1R;KHo$?9s@>dYwTQ7s$-C<0l%~!B70ujxY9rXV+c7DoP8u@N>Mc4sW*Mx3m;{?sjEKeBok~xrExKh3jEX&;a<bUjQPhd2q!lN&2LB!n6E7gW&>jVYR;Y)EMaH4%AG!wwWvf7dij#aq-fet(|;9EhY587JQ#S2pZLu!Zp>O3l9IW^G1%;Ha3t8Ns2H-Ir9-Ij4ovb7rQopbO6+&tV5&3lCvklDtR5&iBo8<j{|dG9i9Z{pdfIq0;197Dwqk_PK!oumIUCV{-@FQSFwHUqnth9MBuoA_dc0`3r3X$UbGVc@xGdX$jL|AGT?BQnSlKVR|49(L*N8QHef*+fZrc-auRz6=2A<hZZ%*p&Yl2Ls2J!i^e6)(lX*Pggw4^wT=A%5K$mo(+nrA~54a1HtI~q79!>_dv(e_K5&%`?V*|J$d>gP1ki9fV%I1o-moX;+M^oa9c_J9jfFuQMgX@Z{TvOMtxVhP{PQn0iLXi+)UyhbTx2S!xjs9v0CLmr~3D{L9fiWY?hyh2P<vD#aUI&n_#0LBXfiIkj0c|)yJG&hvqrnW+43mGrDOh!9HX3<gMjsW|bcl*id@(ci;sdgJx&dv}LK`-j;0t?0p^cj!A`i$sy#jPR!W+tfXaSbcwbD0!(zDRl18yiZ2AsbkkHho>cMi;<OSlbwp2Lbs|Ba{C2c*Z0fty*11T3#ej>Bhg;ER`{9l-7UN#7F}+5V<G*F%cv#bz(3azQT${d>UKpi-`Nv~oS{xdgK1a@rtD+x1<u4Lg9~-fkC-$$>e&BWTcjSkG>q*cX(}&$Bo%+j&RO#y%C7&^a?eVVp=GN9w(|<Xld53^xF4{0TVfCfD@zjKDN7GI_WGSHM6UHuUBKeHq9A=<=h{lcB=~?9ZQH*hVmNE>^U`kuSWE9*{PA1AQ;7y0sA;?dx*4IZ`_!uu(fE9RQLRa-$p%f-7cuBYQCw!x=NXEqSvY#5nWbR-4z8ItaKk7ug{rp#1uNt&K0F@N_h~)A`!KX<@lCa5H_u1MWmG6^<ANYC7r|XfvF^4LG}cj-%QQxFz762L-?lPkRHBtY;3)`7kcV;R;GC0nG#hb0P2Cx%x^uXSa`4;)`}`l5uG!`y>sL7?cJx19P@KQud9DP&Wg+Eo|k>q?dCM->>|Mu5C(=&WgYAg-d|6JTPCCB@*bFAJ@QW8{5!b(lOV=iN2HcRToVi=tXQE`yy7lH-MW?ivpY|4vqSi1NTLgfJfU&|FCnzsaes+I3NbqX?!kzVrTPQLVIZ9@SB=$wBe#|IdswAf;IKS0M4nskOsbJ=ipX42|#iWE%^%V#K3f@Z~_{6Qp@VUV=hxoPV^#Dm_o0^v=)w~Ls$vaOdoB)K}ETh%id8rTk~vO4?oCY#l%cFTl>79oQum8rGVz-jUd7Gxms5M7ktiILPMk5R;cXuB@fSmNu*m9Kk-{q?wpfJZG0gSF9m03%i%S(&j^No5S8|TyKrAlJtQd3o}IFT^PxgOtH(9C@spW}o(!yU27o=vLZipESQ5C6ci(pXo72BK>#3}Yx;U#UfL}c7<!M2qVp<^5t{DOvBoYOMw_cHGwjlw8y*QzC90!L2Vx%rH1d&C0MuP-v9kCVwQiyZ+n<RLU9M^qsDZ&Z3*apcb7bn?fiP6x;-6!d3b9(xeVV-O81z?pYdlA{52Vabg(KIlf^f3XKp2&gK-Jz>D=h4FgX>&(j53$O6u^txr=S`p$$U#oTI17GaF=zs~^PmkUiNF^tt0A>l*1ch)oXRx`ig<Wt(`v82ddWNIN>9+|nrkef+wOcI0Gy06d+AR2fnLmS(2LW2qm464lC35=X(x5i`t*U3idV+FM|(xN!};2PUA}W*)_{|nx+c{f09FM%X-?2yF%D}I=vIPa(jX@#Ua77~`Y0m_ibvHjbf*f(R!UddNtD`izr`1ht<PiWw2~b^(VfEu5=FWNU)%!<(^kp!p6%5o9vfdcJ5mnaTn%@BSsDi*y&6PGbnT{q=F+_fLtiKB&lwQy!`*jkSNy~#X`DirD97Gz*StU*VsoH{+a5${V{J}<+gyr9?Tdh)+&ys|?1Kj?<+?N}2RWPJ!V-$lMHZU&s;F*UWJ&l3OL**}h(`Cm7r+a{O5mP`<DdpQ8g(*4aF6Spnc1kH-*79h6DQ^(y8tS-K`LQO{nnK>M?tr)nu<2Azxe<XK1xX*Wla^0I<?ry71KX6^OFJBb*~AmS`XUT6`GcdKyLQ(9*zUB`g#G>hPm{LC~yP4w_NpJol5>DU@o8CTES^(RHDN{qi29=bsH%$bi0ET05#Lm8E9E$#(;I6T(RaT=Un9GH$8k|nKtLr?9`kCYc2tjLw8}kB%j^+Qt%UxJ!Nf&&6lL>y^s3q3r7H)1Xlai%g(qY11?^IpEwvS0jY0LnqRLN$1u~z7fzLy3*_K)0#3sNU>z>99RenL`E_4hfebwR)fdAeyLwpK3tbzmVYW_l)^j~vl^FNMsh?6g>yEja_~K0HK;8CJOwRAODFt_Dz~C3AWcWhzD{i({v}3c^sx_q?SD3oVEL=Yd(nWXpI(pf~N!k;T{+ebesUoW;#dTGto8q}^F2QiuU!n6H$A0DH6L8>XuGn^Fux!+ojBv&5N{wUbghQC^>9l{if>6cuwNEfJxcW~`ozSLp&i2^-DSvWZt0kB4R{P8(&^nBvlJQ1s_(B>G=$O+8f)>7qb@bvmid-O9Va}0Cur9b!E-Hf;iSdXweqyJzoq%&f^aOPJ3)+yfmN#lVKTvdg?#*L4Y%s|yHe8oBMFl_q&y<74%TtRlM&^|?@bZf#unySCt20soSf9=5yUbTo?IFzys>XXss`!cB=<$Vf`j-TplnOs_eYKq2lZ?=<-@tRl%+z!D9q4!SzDVTXu+t5v5t#UiolJ6Ix=yh34`;F7Xu}rQ9I4-CQ<QWJ(!_BXen`z;zRGtb;AKV|j=e`4qHKAyT_#~oG<sYJFM(?{IskkBq-oE=`*@91uY(8InI`j^+I{&{0PDh3G3+>9(CBRt;B`vJz&Ul*ZY<$y8|vG5DP(f!FP&13blH~&ZR`Ox!5;50V>_pPOY`xt?Hrr!kYy~8OT~jaNZ9I_oaFg>@DnH3&wX)>8Fp@?KyY))_Q9*}XqF`7b{XgmUx;vF3GG>r>)`-09Ngph$=rrx!j3jvq$`JR??T)t$1Emqco{-*v|j{K_HzA*k-glV<z3rL{0$SMQ{CJ&AvweBP1W2MXlNEL>jW+~-;?)9K<tEHNY6^TZr9Se(XBl$6Yz6WZq&3xNYbF`9EnLj=S%XAFJ_0lKAp_r0?-QP;TH!laFDSLVWe5#Q5B$cy6GDfX4<Nfgx(pJSKeDkpI&}pAH5uUJDJC*IkRz=tTXT)ToRComlgqMCB}R9bcx*58g;+gzWB+`7~b~M14C(c_ScehY})Y+CrCW$ZhYaewVa&kXWkcAyBz~<*kph&4s8b0`RCIxV`CU@_Vlu+ByFEpuve$8X(_SUs(r8?(@9qF#W}e9&KSGXByS`CNJ&X;x~@tBTGSL+9fmPFzHlT88nvYYfRvGZTYGMw80r4y?%@Qw2ZwG;ygK;8M+R-IRa4fU_R-@{ZatW-2rM*D*9V4vYiDH8b!P-^*nI~T;m{o?rpa!#3$O)G7qm>x!kIWh3#VW2F_%|iIvcg4U$RD*CEf*%I`sg)I1_F-_MF9WaNrVFeTkl&+&NK(4Yg@WyDMp`aMsA$(5OSl0cd^lib-ecBaim7SwBgzJ!rsAR+S)l0L%s7FUb-Yjye)xXm+ua)=66EWVj^>y~tbxZ*W4xl_H!-!8sdkxU#@VV9$|+etlWp0?<{cdBvnsPk2>0oeucRvXYcnY`LN~_C<<k;TLw5%{8^lL>hM_7u=4YSQATD;1oP95AJe7Eey;-YAIVT$vu!h*LVRh0hrDw_Yi@}^701!zztwfK3$HjMYr=Mw@JWB&2rV9-4(NSX&;;q?Pbqb4TsdgV&r^md*F+;VIFjV9Sn#|V)DiHaC96-y0x`9{M-Jh_`=4VJg0t)&718EWq3$kwizUQT`$9O&c&tDlLkE#6Hei=`)$tFiJl99Jx;?<UY_CrB(dz|gzMJyEN@>4xUiMi#ToDu=Ss&H&P|ZBy(eAooAX>1yq#>j+vZibn=o87UDvq~m|2a{z^*-yly-7r=d4G-?RDD-l@~|^df$AI*&=K;SIkMy`vD*_-_R&>>>6-lpZr3)`bfi!j@X8(u^m*ATWJ$qPvYn$UJG9w>iaJ14T)`AQ^$(glLeErH8ih>Q;5Kmdb@o3M5AXyJK0Vmn)Z+Vs<-BP*l3Vv%&C6hF!W6218sOVXv5E9`4fp+H7Twgt#`*4ntv*I+u_I?KM}V~=DD4-{Qz*xVJ?uAX54K1@b$Eih!%{3HC@jnkic?Wd;&Xb47Ha*2I8nrO9osT&=JDq{FIi2emjsnMV42NE@{xVhe%%J?NSsNn7!$6q)uC~o{P6+w6OuF{m;$TJ%@MtK8Gx6|90kZv4Vr6eQl-8MV9z=Q-9GduFzksn8MXu^rzK4r%q-7PI!vQ`~+YZ&5{5r2O3x#2Ik|qixfy+7Rh95HsazrUpm4$Nnwr)PfP$3HwW7A8)%Nhrmdu7r@3xX&gG?#J_&R>=Sw`Rc#QqZRgt|k=fr3U+`aRvA1j)9k&kQFrWEXh-U@#5OK?8cE0gp&;loarbX+YeIr4E?;)^dj-+<4U9Z#*!ys-1`AJ<(;KIbxcFd`hS4?N7y%bJLv_~{6M3*+S?Pp1?@qpt#e06KAatatVgP+X@T*hvhI(_bWSIF4eh032DKZHS#hThn6Hf`R$%B<&v}z<hp^XmOwcA6;w6$zlWLq^fZ&CMFrTr`JhE;v84?%k^+#QjEjmd+NxpI$Hsl{o<;t#eoBJU5hoB(DCZHQ4XL>bC?*xz}tx*Tc8172hpT(WdRq8rsKqGPXF2wVWLsj(u)=I6AvDBZgth+o`C&yavXkd$k|>y81f6JP{~GHSx|ZG4}f4NJF>vV>OOau9EXb{Vqmt9<eigfIbpVS2s55r?#nQoz4(nYMf@v)1U5%|@vRhkwQCcvZ`%4y_0wLY@X90Q(=d|Ky_B*^Pwhj2!+%}&FR$2r71(l3UHCjt&~@d><Q~`d0IaFSjg&2~3ppo`avgLSBJT1tSN5`8RwfUfE${_x+&Zy9)`8HA#m}_k-tDKMY}7{UjW3)B4{hAeRTt-jci1&Q!3BD6IypH<f_AjAFT{;|JowzGTloa;piMCG>xgX}%j@*vxi4bb@wn7qd}U+;H&9O$qBY<IDLnz#mzxPlrTH)m180X_synVR!%Pg=!#}&Vd-{hs8kmxN@P)+W53?|EdxV8|#}k%t@HZflw`8}?X?yU+>Jvk^SKr1@yb(EDJ1t_xde7G;1G80r;e^TAi)g_H;3wXat3Fzf17l#+h<Y|K(;M4>Lo;&dFMU$}#E%6l7uoiY4&cT7C*aBEI3$XPs?i;l)=SUX`p6Z0(QiD184!7B0Gtvs*Tc!NaU7)J#ygM!hg0U{Y$3p0q>T(LkR2pu0>_S9`4g!Pk&D29%l_qoao(DlvlSa0=+-vap1qi7qfv)9l$`B#30QpL<XJg6Ka=Gbj%^CdgaL=f_5{SDM@e9%cZUHd8$_dyM~|V4syPvF0)6o(&KAutcIKluAiAHc?(m<I_r<gTD^?roXB)6(>LzejlxOS?%$W`2u(W;wjMO|0tcLqiyTz~AY)6YlvPuK?UdW+4GsnuI4@oEkU+hf!Z{TL~itgBz5yF*$-uKBirfYuYz|;vSjN?v5Uc&myyl11jP8TaCHW-;(3^<2*uE#<t((V9|-Sb#hJI&|4txoiVfo)gN$?4mJrsYrkR6;;IH?v!-FL?=_VJ9Mn3^<iwu9%Y{VF{f<2fKeA)SPX+$`g5D#MWC<7*`F5oU#U*3!Nn}($l`bV1@8<HE>Ezw$|)inyc<?!57_16FX=_yS<Y|w<=YgUx?q-Y*ffbFU`fEvlshkw;Y%&`C=S)8^;&Dm5Mf;aG78D6$f9Ovhjtk*hL$XR$EejKZ(w~9(J1#t-ye-J=w-|-Lve)ekggyn#-t;Y-76W41OZjJ7t*mqObEO(q17cwdH#AGXa-k$!;ANom9%6<&Zy|EEx2oxe!`1@%G&K(1u^V@(YWjCBJY^%mZLHNJ`CV@X(8EKj+<-xHcoVoPnONq6VZk;P8uPm1J6Wt%l@iPihcYvEy2E_q#39$xgbfh3DkD;~nr5hk~A#z*x91lHep;o&=mbF2~WFZ4H1!60=c<QEYs%Gw#)Z6WHazx&!9&3+aR_rC=x5E=f<j6F=oC^bL#00|PoPN$I-t_a*u4j&mHjgqHF0&bj7aN%m?7-GzObGqV&K5cOziL%WU1xd3b)epdpEbo>TfgA6~hPf-rtFCi)Q^=*H404_q6jXHby&Gm4q=cGX{cUtl!J1JgGq1U_8lEO$4?;XeCx*%@$;&MS1z>va=pS<!E2{<WrjAMwJMudz3rztK8IKSsg;PjK5?UK_ikL8f46sdj;OtLkb+;+}oxN>h^Q`;a<s!cj`6eWj??j{L#EwRw%yS*vzKrb#?mcq9K5yH2}fHm*fhT&JzlrEg7wx=lREZ;3@kp6uuX6t007`hXJ<lP_6V{>-`u6B$sBv_{oG+Yk_E9R&7yg-gtA9<uql2%0<NH^B)8`w({SSSAg)3WCugeyDxMd)9DetjK_Y?D2HB3TL&>^LWrymkBJ6<l>!vkd1J11LUVK!iW9x>tDQzBu6@6bU=??}?vSC)^46og<FabI`m1Tp4dAAU!Luha>Q2-iGP2vq^)d{n>K~#VJ?MJ11E@i(+>Bpp8)gIEP05!~r15O{c^4TLLa$i50W!aMJacaX9(DZcCqe8(a$gq?|k*XVLM+Tq`9MdpCgcJ7>Vi^WiGpkUyq<BvO`grej!Yq?q=Zx6)4HH4m;IBX<fU)1hvuBsx0|<mCC@=KxHHtS7J+G|zcU?RidJQ@AA!ay{Uh#NY|mDHtusz^4qeisKeX0y6_Z4D9r(==MV5IP4EH3%>ANvRmm*H%GeK%a)Zu+u){_Mh}0o4>aKA`anrw?VehauIr!=$l6x2OK$e7qnYL~*T4knlMuY1y)Gv#OZmeoRcrDFmvKG|Uq~p%T<m0naV*Dw<Pu8Ku4z-U>>UL^44m}Z>n;>HU=DM^>6<c)X!I`FIltGYwdXmv;C#^1Yrw1_ckW11!oEmOsL8XJB$k2AzIJ?!jdB*BmTS68yDP^b5htt58E~$O=+*_tYU&=lN~%jLrGaN?hJkbAb*0<?W5T3ncMlv(m%eIAKK)W(a@Ds>)m8xJA30koQ9IA6_9;U|4D<}UG2mdZ9N6$PXpX}bbW&t-#h9AZ(y1vST}V~a3T2}fHn1L!N5&FbqDu;6?-*EEo!z2i=Nzy*0i4-W5OC<iO<_WsYngeYoDmbkrla@{w&6C-C5J9r*z@4-yE6wsf2B!o9?SD`c;SoXEE);mfxFvB;B5TFJUi#|9A(o~ahyLW5AJD>YuyRVe8Dqtvg}>=>-~gG=g0b<N6OhgcIqC-kz08jTsHya^EeWv0C35JY-1vh&wxvD<~W=;E~Omj_-}bDC7%`Cxg%nD_!BK@Qtk69^yN?Nd7jTc$LuzFl#|QPydHkOUa8I=ryEPr$uHz5#q(EJGtHDP{?k*+G3A5&;nbx!53cyp?kU1K-}tU4ftP?i0DHWj{E6+QxwnoiKj=l8$JhXDWy+s8kxeSR*UThO@^uX+eqm~n<LEbCR{P8J+){*-FxnxI_~`&<Y+uTr)bd&|Ow*p9S|K}#ymnBSYpo%V!(C$1SP%P-rUdI}QtX^d9f7NRCt*Imc7RC9@mD%r1N+nzdz`5Dpj$23Om#(fwggccey^+%{bWGn{G37qu4#7@xS92B`0;UuWH7!Hq5_c4Jn|=26F%!<K%&EkBO4H{tNDeARL_w*9vkE6cJ<3ITw>?s&~1Y&*~_qxYW8B=#?3~xZ{b*P;F%>8xcMS6{9t#&j%#3*h@Lbc290fyZW?vH49tv;G;ns*!x?^CD^a?}fSsZ8C$2ql6L4O^m2LQ#VzaL+H^omZYM%|jN^?)ZZhA2}zukv?YG9->!+=wB<WF>+MxH{~SZTTH5=Cc(+K-nxE|gUR_KMF&Mfu|14nIGwi@DeUvUdU&o)T~w$vkw<L%GoHL^iGAgk&oc_Zo1Lq8!I^RnYum+c_|2`vfw4u}2u)hF^J-BO4esQtTM8b6kF5+gBc39l;jj`FJ_1A|38<!l@E@M-4b9Q%PWFvdZD-mL4Tz42(T<#oEgi78}*tlZz90%btM4#AA^qvD|oDGcYs1g8>)B&7r$2K$0BWc^ig4TuLDul~#T8-nN$)A78j;Y<}SgkR%4b^5qOaQFPn}bH<3(FtDZXXQQt3hBf`FD3ySn)ANg4GZVOhSvJ<=x~@j7M|Z8#TvJJjJ7N+I+&=T(cIV5@TiK<W^_p$y2!-L!K+hVO22k%rfV!D^==w{mfiFb+MjRM5a5{P!en!uqNQr7WeVv6JPT=D!BSy_HmY*j9NN<`sxrHZ+;XD(y<-zSDb2V?JAEG05>u|z{7LQ8??8BLj9#>AxFC;3>BnI8i*g0E~HAx070jK$@2{<uY^fGG8oI3`l-8m9)4W{hH#^PM{;b7Yt`{KeIHwoKtX|SY)j?O=M8yxg|lSTXar6iwom}gCfV*@izp>t*~bnEQeGk>yNI}KlmI%0Ctt7mSdGa`V}4VOJjZaQ9(&|D8Q;Jh!6zV0ap4L?05-=D5unCH~wHY_y;q*<nf;+(T5snm37#iaaGgni}$O(z3NGVVy>2(=%!!LE{Xae9M@<uUNw76Y&#ok!bQy$j|tQJU4j95)G@gr0P<8jfn66<;i*I~^|~b>&HRaBb+O23*oFe{zru$$&G1CGg@;vkhm2OzNO6?##o#yivKPPSM=+e7HPr&*?jL#mFnRd<XLsI(y&F&2~baf^N-kCID$KdDWd{GpctOnC+rbr<+Pb?^M7&S@d$ovLq;L`K39(Fp_uQmcEkPVCT}7XWix4I=(oLD9eGl`fYB5{ZVlnB(Ln7Ov?deBNxcwVKqfK2YcY&ZhJrFk#h9dOj@{|i!w>@D^Z`Uz~f{aE})bmoVdKR5Cy=bA_jK9DL6ah-N?i5D&1gw4l>#)UD#kY@|xQ2-ShBo2Px*QbX-Qf&JKs}*a)4#$}+RVVK;5(zU)^ZC<f+2Pb1l@Gi2NX;Fghm?l^CA(y`-QHz^2+RgRTvg5NM^>Mt&3GV>z)NoQdkx}_)it@FZ{Ty<B;?0E_ukGfNqdgljUEaz;?kuInFixqPONz3bDgId8{T#_oUm<>cwR-HN<Qt)wFxRc$QDCL2<&#Sd2a7lx1wO!^W-~u@bJR?i~#2zxKCEfngn<lW^NoCc^*KSgn7ZjiL)McH*C~IJ)SLd)D=GNRwmvdODuDIq>OU2vS9B*!v^Kx!1kRKLv_np3Qp<CCg$RnjSuHjxeUF{}mp#d@ek3utDRA!wIYc%kRq6T1JuaRHa<Nfo9G3^#zLyt1xBGWkz8&qqyAxaRQkn^vvpfmu^SC>Drr^4qH&gV)TsVJvS6*Cy00oT3HMh^-E8+au@1GtjDZVugrtaf}+oi8QZaL7>zdGqDx-}p)0tKlb3vYV5uUeS|3>Glr037E8H8zR!-)M`LY?rc<dFyc-OoF1MC^RMSJkV{yd*k~sp<`A#<2J9rCy-2-}cMk*CMU?}%V@5uD18QPKqt=<iS7F*$(hijg_^~<~ZB7QAL$_OFc$ZFV;w>Iy4Y=T1Our3#nrFAe&gc1s<4<Rf^i`M3ajc$hNd{a)IS1w?yg3)AM!GpLi|2V?noFYg>{kDbDw*>y3m@V4IbWL5hytHZ5xOFX#DD{E<2cwL-SfWa%#{d4nRZ(nk>JsQA68?w-s!V*953Q9M>_4(90#{QhvodqvVTlADyb&yQU-jJv(aOJvYg8cZOTS{=t}%#e3cJN;3abjpxU!~Cm@L|ch2cigNqqB8TmM^M%I?M!F3c`p5);Nnw;FQmvr72$qD%sKVJ?rOkc9bj7*Eu4nr+?<+KWz&v6E3Cajxw_E`sCybQz9#>;=X0r(j?mhe?r+R^B2B~w8eux=V7)v?|Yf;gXpOiK#m#2gU<FzxM<$q5WNi%1-pX)9flPu-OsHSDHy|D;KN+U?{wAZaYA)O5Ju&Ni+ch+_IqK6mnH>txTF<YGDPd5>P~%+cmdz?GWw3thR9mvGr(D9@=VbZfbD&#MC6PRHrR5=t7`BgvLimx9eN=i=)*Fi$qAl%&GdFjAL8PRYPI-$xRqZBM|KUr1xFIrMGI-n<Do5qJ!2J5z0PLUn10BZ1v-p408bSIPIc(<<hjbHc-&Wb65oCe?Q2EQrB&ifW9*@9LPXE0UF1Lgz<mxj=ps?<sC*U!B!H0E-_j+px=7j^lJ^vQ0qu<tCdyzQ#3sv9m{up*wqFOTs1vu<X2Zj#_JZ=bqe{tnqwRZcbotoI;EEB@f+wiAZk(o9sl=muuAq(EYBSjf(Ww6wq9jw<YP5q?wtX4LG_b$06~2&NyR!1Pyg%zPh3{uewdrEs5imY7ymt)_bpvB3%ZY{B{RW?R3-vkeCx0W7m6H4DX-i0K;@hU6!QNbYs9}s1pz|oM`m<Ugt<{c-Z-cxNFo$UM@+tf~zmT&mI26wMa)a>X@@A!?Rvds`FXX<)^e2zO)AR896zpI*Hmo%XNw}&x8RfO&_APT)F4Q1NU;UQ`=}m1Sj0Z){|f(3(a~#M&bOlTvcTU7h8U9s!`s=fR28yy0e@|)`aD-n-R5*mxF5V%yGClMLhc~Kl@06i*Yn3Fw6yNkHO?mZ0DWXsHD^SAt=icAtxLUmfv4S7?=&XBw4i4ty$$bOoIB2^>E00RD?Bf&&;!K>Fnll=r0Xz481$?M2(#jJH9P<uG`3VveCU94i|u5n`ZvR)zb5<Tj~q%4g)9U_2opyrI-AoJ&`Sdm*u`B;1X0ZIT2{?tt1$=5d#~`0aFP$R|No9E+$~XAjhGzA8seh7Wf(dLCb#9J2D)uCy&hn;MSGYVfrn4#q{TJdd8ToNW+b)kjv6mW}#Vj1D+v|88~O>(4C+>@(3(jtsSHK0c@lW$za(gJw|TSt2w-S0=HvdUSL;^C3GsenP+TG=P`=ex-@pr>DyVm=HA-RJPhszY<J2p?#_BA>o2>aW9T-o#zU%rSBNHt?sxZ<SIilxS}vhINJ^eD*Ci=QrJRBZ7sx`;uCd7C&oc^JE$1K_VIo*|^y@Qk!+G)h@srbPn@KJlcppVm4Y<-(bbFl9?Z#}KL^2AX2ym{(Jf~hz?8~v8H;Ix2@6&QUZm|d#U$~xS$&IozSUjXIyLzpYi|m5AE6;~B?XBEfJ6GPkKqlEE*@?uUbfQ?69d^&-pgtVN`vYtzT3GQCu<fT*E&wx!57plGG0H3f+a5$KQXTK-9~6<G`+5IFhW7moX5o&!UsU|Yz${$k7qz$&-VC5R{yMs?&84jq5GxJ8&uwp)9g%I@zAQ72)V8O}2%5a@htea};I@}Z)>q#z4mj@1b_}n>&jT>MJqh?el^9radV`W*4EtrpY@1U(&sZR*x()A+Z6}HwrLXo^j3$0^?R_1Mc9){uF^=v?`kb6NN1M5X-7cHC`(5&UMAvS!*AZ&MwvWIG6VkQ^fDTB0Vc*G?-TJv<N28<Y?B@v*^UPrU{T|vQmHu{U*D1M#5<W&0$J#Hcdptkw7az593B?-s$U`@t<7XU8d)I~JD8QK*c5LOe=Y5UoPm9(kdYO*xI@yN!T0{zOTNPZPF92KeX7=)OQ^w?$h5i}~wCuy$V}YCuCyF2KX8?#?d)r*Bja(0>%IbN79PqGm3D+rUBG@lSX3Oc@*C*bAwzEb~&>%^#B?RYf=lmJ&a{?SNcJmA0hP+Wu+Z$ec`}wcOtNDKKa}lJt|MFh1TrtO8gpF-mB`zap>ym#r58Zi1GGpiLt&Kx>SnGNF32Tj{md=C~c{jFmRPCPER9%YI<rm#<&-ulCSu+B#Nj8tv^}}h>4`&C8C!1rvvW3)l?9{p<mPdd~!+i#J>~1<D6V|bkc*E8Fm=&Z0=CN02i6H0mvYnI}UsR_A_z;xiXO0_n63<`nWS3~8cGrE+pV%X$=T9US*Bn^g>jWJ;eoZ(L-Ey3YVef3ifhkeV_1Gux1jRki&L1u`$5rl19J*sYs)jS^G1cx-H1)UwnO&(rfW17U0_t%jxeL1m(4A&8wxOGltpr>zrzGHVAGsb*3>Ng`xTs7GdHp<Zs8H|EU+=ALMx(>&#z+3dDF9Cb`&A_m;0UU5q;#BCkiPTR%RZmSQdED2T78^3f7KOBXdYi~oDb2{gW3K{m43bwke6s<=|at14~JWx5+l`#YBLu|d$3NP(`8?cJY%}X&UPGt6J+dY<Ci1GaVpyx&c??HVx@^DV84SL`gSpo77HX2w8ByN{N;opHP7i0dp)_P$IeeP2KJ=l9GGJ_!W;X%=lq@17pZKKT>dzL-w1|toH*}9K+G{=%LuCDyl@NCcRsc-L>xa~XIa(z=vY+lxt4KnxO?1}Z!5&}>sR6)Uar@stQMzGfQe;Gz$pMq{G`4D>pcLwxqhg_^+RfnK>F(xJ1tV_-&eUfMB3|0y_r<?zGN@qQ*&Ksbwt?jwJ51m7j0;@MtJRAzZ2dFsk$zlxJu5&KENlZuX|m>B!B;UX?sib;_M9vfD`HET)Ku8>FBO4B$i16a7nux;~3_*Cjrx_l0Vrywb%PqyQN1j^Ob^c0f<4J>_yZfqe%rUKVoGY#}Am%%L``c3Ah||PR>c-qJY8m+sTaws{39>B3R-2-J_Hn;}Ef|QLE%yQtILIew`e8g+1sxp>mo_uLJu=WPiC%?aT9VDsq@z$E``^kD*JMKP3;pgTHnT%rEib9Cxh}_lRh}wy&r6&vj17e)5{?X3v&8r=8zng08;V=Q|FkegiIwx)Try{u=rZuvX_!j%DWnZ0Y<O=@0PA*(NZ4-Yb8A^^^bO2RP%~;QkG`#&pjw+ACF)fQvBY(9PDq*7OHBKNsj5=#m^)eqr_hW*dF{kc%H+{XF{p0O!Z&>KhQb_<q#+0s7Bd^bg?bdjK3?n(Hx~FgCxKR-1C9c38dn6CJ7VOyEDjzTe?L-+-?Ax9`Re;9AZ(Tgge^j-Wq)O<N}c$7g37TVxtbxciS);Rl#=VsFK;zn>_+f#U$NT(Q%BQic5hept?NoOQl~zkUEIG&s0UOk1)Io9%Fd?pu%qPXB%?`2wmB`#lLr<F6}$`SZ;21MK}BP5KQucf$r?0VRLpVgz{{r2MyUpPC=Q@3k@X>Vo1Wzi{es{G{1qH|Nss;1}IbjR3|^Sk@1)&UZegAK><#t1cztoIJRG@hs?NI7?(UYJQSetj<<?o^@Abzj?IlE9a5ZcM6E4Fpl+Ed6JztZyx|sit>!PL|4y~?7-PGbF&>4p68?PKRL|40ec4}>8sB*6oB=rZ1lKlSDv8zr%d$^;DYo39+&z6&T;oG2mJt&dh(n$TO~KXIHTp!ZgzFc8|7yq?7j<8bpFI4XR$A>wIAX82bgmuxoD1C>M@t*%nTKPRGgMSaT(RzISWdSKyTk~;y-|$ka_~Q-n{D0EmxBmG#jBBfb-*B`VB0<X=b;6dEfYA&x(P$G)Ep7^U`l+<Ok65<c+f1)^`fGAD}xKb^@z|jJs0F#ayn_^yE(*U3>sI{dxdhXK*G1?k=yD8`bR>o4s^D>f}l8R^F50n4WwGkbMI#Ae={AME-oIu>S#W1A(=5^sH>uWdiC>;Le>~%+U_tVJ1I-y=t=C=^7!~hF$XV0`->_FK4@))*670OLDQkUer|p+q5nh+0ms*`TKSr+Wf*iEGfS;tn?Hn?6fyinCLF|k;hUKlZ+B=IHt2Dxe!6VEl28$j`QKVc;C-pKY-sWvr*CLnq+G@2jm7Ixi}ZdxAY_}v>VsADf}C7$ae!U3M3RAxN`D(4A(To7k<+0v0|=%3kE#2<TEdjUGVPBk#6UO%bz%BSIU<5&pmn8hm%AUeBm6#xu$-QN>RZDElZw{X#uqXu-zfH!HJJ*ZiB5uJ%uaReEfFx`T<;;BY)ED7ahCr#I-xOL5f&!dB$AmyChA1L03r}r?&w^pVn1#98T2Qb^_}sCh;5C4#@;Cch7BbqRu`6Si;Y7T$d8eaokzIRh}<kIdmuG51m1?&jjv0N!Xm3kzcs1Xm%?qUmF?~LG5`7B@=e+%gf1xUL2H_RLW2HC6Bgrm!FcC-+)GTlHXc7$BHedqf0tw{@n8LFWaFu0GrdZjq3u@HvuQEjWxB;KuwD4EJY(FgO}SR_jWtl;{tG?K{o0D+?4w4+%QgDQ|Cu1Nu_kq2V^=Qpn*o0^Lb{Y%W<v=IHOSVY^(Qo0Z=P>Z*4qo$vwowtp+5pe%_J40s9H(ZFm)P05k^##rbeL*qK8=uG*fmww=|#4esB7*5hDcuELxr=x9YDIyrm{qU6~x4Nm~)rM?b8%%tVso)_K{KXLjgaItG|y4)xyp_v=Nt~UjvYh@&R@u}>|U+&9-pKZKA`W%OCJ2|=gLWxHL)+1vZzDhpCHaOc!`5gZC*YicMCxQEuvF#g><h?(au)SBF`B62R!){7Q(gH^Psa*U6+_FEWie_!Tm7a~-{B?6+TPo0p@(Zv|aI#S+k{dMv*Spyt!1Br|3Aj{8i=RjeT*0CR^#0>({SDY}xaSwnT$^*LPM|xpQCIaUG4!Wt^%%P3>`^`>r#Tb2s|<YryC}9?(-(Jg@(Za2bHzy8i|CJTEseFDtptf1%4&1W$Z0Jb_0wui;5ZRlj>Bc~di2trLgpk;omMrv6+7O+<^?#*#LAyIdqInVy-Wi$R^8A4cV-)|z&)}J$>ufNa3=lTV;s)&+;g_BJ9=*%{_&}pQ$IE9dp7FQ@GaKkRbX$im9Nlw&ej(DV4go^yQ7z{>e%_kD?%OD<JEeu(d}1B<(SK>T%6PYDi9pge|30QwDHQ_<|4bQ?8>9<SCE;reKk^Veqob+uGp*ixue@xSToyj`0>dT^vXmgxp>tWOEmh59_CqpwFOt~+$-USUR=E*FY+r$msjl7eamrtl~;>x_^M(SjlN=Gxwo$-*Gj;d!d6WGtHM-_^c8Zd@sqE5Niot_mMDjAC-9P!dqs9WEB0N>=CkTwC1c_we^+MtST?^3poD1sRc9nb+V656ExveFGd>sSt2jlu(derIu@i8qg%1h-u4vF>q%It=vW=IYe?%`Y4gQSTK2N4PKY)|EW9Tn;`cA+(GID`lCh(bGIN|n=k-ogvH@<NC=<?A$UY2IfK8F61A=en`%Q;-)Ck_Keqc4N*NWh6|bCF*@*j&PwcD2S_UUt)(KXDS#9s_&1I&%qMN=yI~4<X+P9$R$#@+htZ#w)QMfU^S5==LSw8*vJq<L>sDty9Sb<NMCo_A$ABCr0~-Utjsh!dU*5<||Z<?`&E%0bTUE;wLXR)JKH-PQldTC%Rtk-UM7!b;mef-k#3|`bm!yKY3YbN&xmHEC60kl^92)E~%dkA)mYdorq&aw_o`#Vqo?b3ZeHad&ABJvae6PSbgUrxCsouVATK|S^qiwUjgiQ#}|$h54*#6IQB<|c~Q^fe%RVqaB<wquNdAiQh$famiURI3&)6`IPi1d_=!F3!?yJu#<&7_(SkQd`hxO4Tlp3HHa}wVPl#Fj056iO$4_3s)JVW_Nh^Nx@}qp%>x;7ac}T5)f>~M#z%e6X=>7`LI3LOJD*|H9_(Ic{aCHJWmL%f~+n7Ro{qjy9pJVyu1U^42_T_6mMhr}Bt;R+E@*FN7n*8OU`<)}R{_%q?A1d|bZW<)#%d2yI*5k{0a`$M%oH6e0mn&c>-d`SfVcYt0Y-^wCfBTPp)PyfLt?|(-zr3MhZ@-+5LV5r4?FlaSTxfRxtm*SqY5jB7zZ^nBJpb~$h*S9O-caKUdlBpp_xO6OFCS_A>rFf;|9g5K-(;)(dExyo-`V~=q<-sB?ekvw#XQ^RS+K_!etr9n1#F*3uCFuJK5t1kzVMUH_epM_myxe?+WtI1e7jb+KX(3619;~2?ABK6Z{fTBF%Excd2fGgu;2AP+8<NrcYJ00V^RDz?6yCKyYH-C?T>xz+Xt<E%uqANVQbIGC45Ge72Q7DMNaOS2uAesH1YOl9A66WJOMntviz*r{{}WDo#X'}, 'wavenumber': {'filename': 'splib07a_Wavenumber_NIC4_Nicolet_8,900_-_46_cm^-1.txt', 'sha256': '166eb0c9e59fc5d24e30a22799cfc3f8ec64d99e611a0ac2eb8f8d7e808080b1', 'data': 'c-me4xvp-z(rpL&3FsY;pSl~YIYt6$$&zyoIr0QZH-AHbiiD)h=T~oI&An%f103V5zQ0MvAcIkmQT*%w{Qv$h|MUOU?*I6&|L#Bj%m4m={D1!6cm2Qq_22)G|NsB^-~NC9>;Lp0|Hr@n^MCu_tbhII|M|cC@Bhnx{9pfi{_D53fBmO_t@E${^1uEM|Ed31|Brt?f4%J)ZTJ89f3`M%fHUq{2G(5n8W^j;uYtDSK7N7cefAmKz&W!&2G%XpKJU0?+9#B)qiLV#dHeGkIB%Wy*{x3d%s!{5efnt2)85RxJ?*`-PMiPSpJrgL=bZ-nKHbxv_srpG&%Jfpvzf=heAf1~r@#Gr+Wo%y9s^I??=f(CUF5w+8=iKLahIpvZLYFF>skGH+I3dG*udKR@w984VRm>{yLH<6{M*;glVSX|GYqsn?Hq5`#6WNRc-oP@FYGYxXwB>}b|CM|nE&>*qpvz`f3pClwBKE)&0g1O`wSa;+TQPZJ#BllMxM6aw-<KEMm~iL+iJTkP!@C)c4)1?kEXr(SDE&P3FrG5SSt)-V5~CjecLY6-kh;9n}Gv!8(8<;V_;;zUjyy!-j{nLAG)W_>DbfL-ra}yCG3-(@wB&(<9*4J&v`xVxvP0!?%68~ZD8(jh=G2_^0YZ$b=n-;vpsFjLiXRleCxD3`&6dgEt1dsvLcnrv@3^yd)k#VR;FEH<udJR|Ms<!C%3S}JbO1!8#y<8Oz#~3_O-L!y2#`Cx3A4#w89Q!z4!67VV_mFaP*%435cKzBO1uC%hUG#Z(rMIWQ@PI_pqV=q`kXNn@_3JMx4}X+YCpT9a?|p*0ee2Z<+SIw|;HTMq9W1$?Ew&10(-l2HH4X)1IvH^qD))$?i@AtA6c?sH@XH4PF+IgZmUpb3V2gD90s2*VEn+(mZVz^_mMK3fd|Qbg~g;flfI6dfF()eLZb-)@)v&{jS&(2JQ;;8i<fuo_5cF``X=4oi<!qr(O4{)8<23*_SonYw2*JOjp^L)q0(FKD{pTj5+dn+UTEgJ?$LxeLZcCOL$el_|&+8tXW})vCgwSZM1y-+7T=7@wB1yEeq7cy052=UR>SNMs@VU4!!rs$Mi%1?ZOW2{@d3^%tsd*h!83Z)cVf${{pdkPMLPU_dI5Y{qC4(uYnm=I1Kdqwfo7aUZ8AJn?9zoaC$cv?$||7_q5L#`5FT)yzObjV(;;^F>ufEw0G_4ec6$G&Frvm%URaGY#4iZ+Kf1sr;Wk(njK=Wymi{sTb(v5RKIrLUZ;(wtkXs$*RS1u)@j%KZ(qCazkTi6r<oo0n&+AeV|wRn%?{z8F+J_P|Ms;J*=Kv&=!$7B+;jAHJ#8exeLU@mKsEF4!9n%3BjRCs+L2RO7AS7jEDO}1)9m3yNX0Mkv{7Q~^|Y~YM>q5L7Dvfkn19!4V|&lS4ly?Bv~9*f^#Zk+ANFw8`$iK?12?DR7}(e-1||$)AZ~;gC`=iR^BB0dP8*M=+p$_0lFifRzvp}y$p0Ij_CCE%8>8;p=Fbw3Wp-FGQR=i=!N-nOL=@V=Kva(RB~H?5b~VBar%oGTm?aYsnbXaMISg@euYoLcnKq0%%f9R!+p;fN_G@;Cp)i*H?09dpPP-=VnSmbKJZ;YPC<_!rsZKk0G{2{fEncUMW7^BU#J_v&XRi@+)gDev-Zt!cX5ZRd_9f=)E$k3?cNH#-1y`r-INIKqo)szk(s3I-ZO1$FwCy={+7{!faA6ClPEXrnIhSc$3{)>rtbo{o%K+xqHGoy~8kl4G{v&5}c5`9acs}OB>@@pt0Kx8QF?qc&k=T*q+Lw4)@ishd9J=oNkC}7+*x{WKA9dQe>UG-7f_U1KdCd;<#1l0a&RA&Oj#Z2;3@`%`1@>^}e)jN1MEEx5rl*ZutJA^^zIK@rxy@WSSB|aOAtp_>$_uo18)aW&N4{lW;w2nAyz$(}G#BPT&1No~5xCdaE^!)Gop$zoy{8?KCuLto+z4MpV4P3;bJ2RS13c}BL0`DA$9}cvnUmf|*_UX7x9m&j7<$@1#w_d*1Etx+$+w5iJZ*H^^8H8b=6KqkHXQcY!<j8ZnjIp7;sh@P;dFE1c+pbLKp^kScq4(mFN2FqPdlF5>$EVTxp2hctJ6k$T;IYC?rwY|Ft{Qq({dBxeF@v1<6|02Jm$EkJ@3=Z{83pkE<G)$qfCp><9!*p7T%YE1#fo9CPcq_+8rOqj#UH!%xz$-We;ay#MtxX-s<s<z(6IN9Wp}3+y=(e%!Sb=Pn|a6a+Q6FRO<F{28Z7s&ftvM;T^EDUBD5|*?jF1-z?J4?2zwYWnVH)_eDh1Tm+XXjTy9kOrr;Hoi=|_r|psbzW*4#zpLy^Z}De6Z3Nxpd#Tal6_#n+!qqg8?=9?*|8wnU_xOLyt_Gjd%?=@JmudSu>eqH|Va$c`X76huouk1eyn$G#mJS{F-yTlvlgJoPd*Aq?kAXXeO$B_D^0hf&(OVw$##8sc#LeE#TC8If+rx<-h;dnd5q`0$&|}fQHWfPdiA{y@<U1|4vTdzS8!!8@Y5l1Rn{XYSW!=ytZeRP^IT~@-hJl<~i><zLa_wjL6**V-Wj@({e+xreH}tt~opuhMPYmSK$^wnI)oI7gzsoN&sr~F8?`~Lm_WbL$376v%i^J2#jIPu6y~|~2j}2I-jh3&|#>5+i3tP0DO@&xEPo1{K3iAC&kG5^Q44SXEhts%jx1SyRB_d=PSST_B19Qqii)HOWd2RFkM`KsKFTCF^b76a;gWmFsc3<E2G#(r*q#O78-j~Mpd6|}5>Ro=(!<kyb#+|F#A?A9tw7=!MLG;&hQRjU@@--jR#<i1OjrQH{cv>z|>}R*{uENtsg>Rd1EuQx%`+|dO6RzP$mVH^D2V)?NY@?>(eAt9**!Xq<TNry-Y&9%aD^G5=ZdoAgFJDA3N1YaHqU;MwyG$EhF??RKz}&D4h@?NZr5XaYa3ON5umj@3=cRE9EiD_&UZ#y_{@TOIr|)tr*;pYf&jumCe)jz<bYD#ikgxx}mjZ}c^lM82#OM1xrT|f}ztaN5{P-2p0peEmUug+&VmuB5kx9R%0zeF(<!NK{y~opr&~yAPaSG<^Y474a#lX1F@U%B}(ey9ksg7YvGsU|-ZTy{c$}eWLfd@Sun?wNKOY;Kd2<};avBUoUmOUeIJuQah@-MO)^LpA9i~sSUD^k393DN1pgRV%^vM<@%cbFaGMxEsaLg1Y8ixo}aX`_+u>uG0;{po!Prz;QxAfHzDWvp0Eo;DWDTwX#ZEz`!oyVt*n5L>UmHmb8f9yCWmffxY2DIy|39Kcz)FjA~-e@ojAI{}!pPMgD^_>cS7gX7t*fxFAJ&zrBG)4+7t2|%nmGk<(2hn)b#4m3MN@8ujm269N72j$YXmtRD*P5&atM`0%bXVz)&av%o4aM%ez7O?qiWAoN&xyl&FKzQ5CkN8m72|#=6wD{1+gYMfD{{awhrJJxlM>9J-82CPw7~^aC7wfL>V;ZWK;y(Z;`qV(Y>eoxijagxb8AdMC&Nvoj+Bx4k?d%T30EjXu)5bR+*T298ZXPrO_YN;%96H5+0JPQ1zQjFwrYY?_a{60h(u`Yvf&1=hF&!-}BPpLXyo8ZJPcOe%dl!ZYw+xGmSRW1vxI~#a00My5xMhGtc@5wsH3K~=$b;q-4hy#Xd_e&Qb|~|pypdb-$Ij-~RX_;2h0>c7=bgJqi$dw0ek2Fzek8v{nS@2Uf$L{ufbC~v03Po>C~*k049X3Xe-V#xTLg#DsrOreg@!ROqN9g_=4azelnGDm2F}s@EkG7*`CAt6VE&fHbCW6Mq2zkddHu8qu>G_M@LdoZ;Ktp*h~qWPmRZmEJRWrH_@4g!aP2IcJtD;{$HGv4Yy-G{Yy;r=$<t<+-m=;80naq0o#!VH+RF12Kv-;h(Aeken9?@<AOnyUd^Biy&d*N(@mFjI<&4I^KL*ArqVMEPuIWLe!n!FvUx3Iou>2qcF#R9{5dYPxAcvtJvt^dtPZR(<=f{JFA07+G6AOP&4|-ni0}Wh1Q2=Z|Q2<O|+5>c7+FznfqLe-8zP_{vIKH$8Snc%zI<W!IDuXs(V+V*-Z{F<uJU(Fg#qu>aKn{b&c*MtktzOTJUbpt(7G_#nV&OIGIi$z6S8!(ImQBETacK-(U+e;GU+e<JKrL(;tEUx8`|FEcfXEmhpjd0W7fL&CH02juh<UTQGP&Ltu1u^>4)%#H$J6G!%4WwL>#Yph+T+a*d-Uzi4#$mQ%W-pMvR?yZ9#guxGBI0ju1rj6=-iJj$Ji&n4g-iSVF|OjGO;?@T$xy%Y_3cSrC-FMDdo!K9s|VB`4?Z9nx{pa_}p?yd2C&5u1qYXF~ysO^ybRMo4vm)6AxOiOaLaffPs!hD&V^^F{R&?i3hD$CIGQDEn)B(`!2s|Lw6SexH7Sov$-;{I*FgTUfT{ag7>jH*<6`eNN=u8d~P>aCU)O8S0-h%xiYamwz)DXo6VJp)ydAWo`urRA9;a#bXcL3E0aPgS0>Gra%JLshs~8qp|s6YJiZ<IQarwF+$|p8`mRu}fk-~96YlU|+YXB>6I(ga==mB=yB@4<PaB`7xLzx+#qwrH9>=%X24Y#7Ef;q?wsHu^9A?YKm5C+HiqN`d%lvmj$^@L}?LI&;6W+&)FR~%aY)a$rjY4U}<!cok!+{W81J_aE0DJYareWpB_Sg!?Y;Sfr{S2!U!ckuzpp|Kk&uzqh+%XTj!l<@#FletYnUI~^>Lh2@k;4G1x(RD?y<tixw+J3I{%$Ljj^kKbfVGP(Ts-<%oh+{D3S0I#MP;)i#Aad3z8p&n5TRwyb73XhHIK2;d)e%E9ZL(a9bF1A=dhKtxIeVwBi8ixYanOAif_K#(WL;hx(RWa@3uOLmF##+fOvGa9OtvEn=rEr<%)4~u~{hPv9|jcmwXNndWp&Nx7_6jM1YvuwsN@qncnPt+G#$w`L8iz{VidS?Q<Kg=a@Wz5|ej{GI2~EK%63P<%}9@g;IjDZuv!zL+3#w`?@!Kt~f=u9m419SV%|wRySdCqg2*(vMv6WXo^)fJ0H_6q~mqRIWeU%J-691ZaL9T0^+*1LMZ|7g;MUQt@v_|XSd}@JmO>bK8q2_WlAHmN1-%+#9JsOWyC6a#s-|W9kN<a_m$e@Lf%4}WQKC}OGMtVNz1eHYb%Gl(PJT<lRu{Kwqi%l=FJ}DvY0Jndqp^i(kPofOeqHbYf1;V`ew@!0X(fvvMr8wxkQ<8yJO%w+6Cb7CS!mr0T23l-v0d0!Syfx_>l%qbrZ(t6?s~m53}X?Y<v%jDQ)9>V6l3$$7dLNQ0y;TIRi7NP>MBSw&afGDU_lc3#F(a+he%DZ=n={YPKB6twQN19y}<g(4udA%<f<O;VA=bou~a)$O{A^7SdzH@3fV}zpt&FK@4Zv>>j7cif_c3dkdv~R5xLC-jPjdd#ald?do@A0N#<kKw+P5_x>Z)>ZB7~YSGtU-jT~Mct>6aat5tVqVpp`G;NQV?^Y*K$K&x+TE|-VYeJ~x4$VNEBD?qfi+c5-7{!(_(YE!iv4_m^=obsWzBO_QGb~|xl-g?v6N!|)_UE6~rxhPtTVCHd*5&mrYcY!~<YjGGopkbad~RdV)YrF8#DvdnUpbWC?40|1z1fk3&nlZu?1JsFPMomWGGA8Rgm^@K`qn89j}wCd;uP7+;f-V2%E_Lr@-W1^z*8t4(NI==-(e_}62NSG4D-EQ-1Q!($nJfN!ner6IBRctD(QXHHw%KqN7?N5^tWs_N#9l{oYG}0r<3&Ua~s~MZx$`?@AeaTd!vBNmJzR~cqi>0P96nlP9D8PnY_h2X-}LY+hd52@`#ZU`k3Vx#O~<x+kHp5xNA37&@R8&PA~)@2j1Uu2@dnOoEUxH?6~3ay!<VZYsEVW>qkDA(l{E;>ZEOstq0wNY?{)T>)jHjk*;nP9WP;&M~oJETik?f<SLICpTM<>j%%`4S=0DU#Z73dISK6&WpcOKvc=dQWwXhnx2N@yWy`S<2V5u}JT3bdXo6mT5fM{1I}&Nw9%}@Q*n5pdvx;|;6S=4FwHxtsg)MtNrm$ts>Gsoe%W)W1e4mOcn@#q<P1+o&>L$dFcIpm5bL!6d>m|J7*LDCnPG$jEQ#mvMaf*I78=yIL=lu2Q&gDUQNZuZl_uAt@c^3WMN`U5MmP3>Yxv>VWlUV>_^$bsY;}nhZC*A2C0Z{7OzaZ)6lwa(nM+^WW`n`mwJH6u&Wpeb00dSr001&6Bd(g1UGyE-tqR%pDHgkE<SflUupxKpkJm`utEtKZpdc*+8AuDT25sB_W=h>sIX}m-|VgSVaULF)PsH|z6xmGqi7QEa9fN1&0(}vJq)-;U#Hh)Ve%)r0sUmBJHvYk9=|B{LfbO*&BqD*!#ltzv}*WVIxxeKLjM%{YQ5Z+AblQVYvF%ZkzYzbrQ5d$Dj(JsFj4x9#P4xBy|HyMgx28dnc&3>N66`28Y6t971H{lRva`yDMMB6H+7l0xG9u$lA`di|t&q8UGTC;>98A^{B00h^1&_i&oDLvh8!lAfHJYo;J;}n@KF>qU1)0o=#c+l+qDwM`!)|CmsrNV^)@_aq*BB{#LE`mG!EsJnLFVKAKCIFn#Eu=pm;Cg}PAQHtu^y%wwiR;=5rQ<jN6JR+26JSsl!9a5W=K1SOPPc@K;^ZtF$i6-07c+K^r|p=Vo;EgI_qlyyH$7#u$%9=Ulmyk~L34cch;jakv$7Q%2ta9uYhXJ_4}koj$3TC!B}^0$k6H#Yk14%hg02UBmc!NnhQrnXn#0x(#Z6o-2_T-8RWvtj&s%;m9JU6~9LN<Q0$1^40OzWZ55RIo9f09LE`V4hRwwap9LNQLpXovOc4!m8bZ8R*>*EC?+R}<I0>%|}0CJM8qI1yCxaAiVBQT|toPQ6B1N?X^XPlz4**tPsMc+9vgbl<gnqKv=?Q3;%$5(2>z;cZlfZ?hu0AIwmfc}NY8HiKlb9>{=y_PW9gj+Q7B{8M2Wo*&5y+Apnw@?}ze;p4R_UTr9aXaHC=<~lT1KVS`YO|MLeD9(LrYmy*bXVpG@L*nD1MH*+eYouLv=8wh9yD_6wL1CkGHm6XOSppv&0=)3<++@}Zh*9_GH8qqv*kGi6naqXB&+EBd#h*!0M#2jD3>g@9b$akZQJ4OI7QP7w5i_E3=G1348$q2m2=kXdIkX3^$Y+qY1!;B@+h0l?N9f&%-8h{0CM^ZrIYYe4?5>5-pL`b$%-!nK1Czv;6IPm$%(64+yn|TO&_4|TB>YzyzXl&=Y-Lh56~go)K(6z>tov?_DD<t585Lw3Z*T|!B$ST)>+^H%UR$6<Z*f{8zGtcmN*{H0tdLx0teXbHKm(tOpCq<KIcUrikmnu8X(JKN{O)1#T~%hW0YTX=S2s&af-~A@rfdI9|PN&!T`Jj`dcp5)ykmFnZk$SChhfR#|r4j((=y@qX(rvS)uea=gtNo=+|r+^|Slq&(Cr^R(#QW&YcB_Q)H((r}WVy2EcJPDL_<V+3XdKQ#N}=u$Rrw5!|*NcAS%8wxpuSTQ+;<Oj_~nkhyH-<PV%*32@nO1N$h^5rB+C4?0T5;UUVz8HWHdz+QiTKh;f$PvDG0fRb?t(8jQpvs;`Z+x*{Uu}#`&xi#(H?^ZGn0mwMipevMbOPH1ORlJkz+b!P7iVIx4ll2k_=s};a2Bv}QtTX_syLixe0o{s^DsWGslt3>Zb%OV&*)r}<brYhF_w_|Y#4lwM1VpWO+hgDLx(^Uf=KGXi%y-y!p!CaYbwc#%wK~apBFEpr8Ql_Q?Ztzn0b(aT=tik)EC1a4`&$-oejYT)w1in}ICBZ0RW~7uAUoqh<8}|L==h;IavpTXDca>1u{LZwe2-wZ9moi{RwwzgxvfqXIRX~aYjo%G1n6Y5n1lLtb_+lxsukZN@~cq#mF)7M4Hw9iw(IN`fI|SPfknoxf$yczKy%^E^H*$f7v2Pj!C^{cZLD%-GN~nY$}d`V6DIXvz1gVrYny+5)l5C@S2WavQk!$?TP7C-J`MA$H0ePp=xB8^shenZ!rM}D6T(r|O_&th^SPxq<Myr7q;#BBG!^b%E51n~w6cWM8!Jn=H?e>QV$s?j`yRb)(!!J7_SmH4lBFeYV8_Pyq<~P_Z0hus%?`(0E513i)s`?Z9G!^)Kv_7i`u7@VN~s9q12ieTVHHg^%WK6KDxHY|Fo}CL(EDSPcJ{Dg+3a3Q+5u3K%$v<Kq22q;u~%WsSajW14#6K!Vaw>OT{b%lItrz&S2rPMfs4EWJQzX-PH(1^_seTaBell1$2VT8Yl%|of4=tkq8Qh)?La=+wBn2AaM?3}=1hzL@m0zrM*LrAVgRhCJYtYeRvt03C(gt;6gTPR5n~*ZdHgN0B$ln5ab|r@2&2!(m!X4lC}zu%eJXCk_u^}|jGQN<!9cHWLOe4UivqaL!~lpJaLO+tbM4*_bcdbhL7f(xv;zjRkR}AFm(4~*+r1w%6Pqn#X*&}mK#bGkCJc)57E1Fm(^k$H1QB@9uYimP{W#kT)Nd=^N$f_KPXd^|$U<t&7Fn3(ndK2<5bW`kU+h&LG2$P)pb$WuB3n6~BWEGa<NY+H`Fl>Gfv*IYf$mHUfaXk$Lva&lVgQ`#CPb$@69XXs_5tcpVS9|If>kKJ$3<rVD8ph(Zz;n9&~A~16kUCN8mJsr9x=Z17q%VZnLES^pp;=b6gTPR5rcv|!|J5(J<21-S1#C!FMdXK6S!|~h0<uKTPTfa*oD$HtDDe~o`upc4#Nu+E1*1L#7b=C5#y_4TqunSDvua3wMMxzp(JFvGKqOIPb<Gzt2|<4fp@by`2s}BW{0Pi)k*J>T4l3CR(Zt8346*TM(^z{j~G1pHD88yQq8USdfP7N0Fdu5lzx#b;*Z#?E^q*FUCseuuh)u?>M+MkNQ!fL#E4qF-BwNx+%1n7?b%PcG6|Eu<q_ixsaa*v7B@j0L@-@>#GoW~v*P1rskjLwt`s++kw0j4LKN5QXVOMCoYhGq>8w!t#rl|1QmCv>+J2t$h(WFF{*+%tYrW+ck*~IL8d)T^9U93RX3Ms|#7+Zb(RfgTkZg~|^>8Le03yE2X2<3kg;FB&3Z(=&+xTw85*JDd*|n9^h>R_i5`gM^?LW~`{`^?)uhmK8<E{9pE<UaJ8ZmgS{305uY&H>Pc4!)bTYeg7#7Eg4YlI<{&Bo#{Y?;q(WwTpzCdQ_?2{A(kt`oKaqAGvY3BYtF20)ymUrGb;O1?cPkI~125>IwK=o2sK*W&}=F4UCrP}uwn-s5`tMRfSDl>;!Hi2*R2i2)F&XnRneB#s9q(CzwL&YF6}04R070ZN_k0NlzJO1b<jlyb+oJSbOr+mv!+cD(AV)cFQD4zU8*^qMd*9byH*%aIod-@I%#F7WiX;At)oibJ<OD1KAf>=^XzdQd_G%VuM27fP{d3tM73b`Oe$*1hT&LWNT7jl!0w^}?2&%Fh1$-kh+#|N0ZN=v7DLw(^VRdcgn`xAmZ$)2UxP90zaq1J~_kV7Y=Wz;MDgKo6^X(0Ebr+YMYNYy)g3Yy(W!lm+N^6E-b$$UHH?8<z)#OU;%KwJFV(549=HmR#+$LTQ*mj~D=Pin>4lEV~H+!<iTW%^_Bs;wEu}JS{hDkEf+J<>OVy1A0AecygF6pZK!M!~i%)<xT+>@6!f`D{%re7EJ)PDGQ~PRV<WJo3c=fH(MwrF4m{vp*H34FQ`p9JuS5<m#3vR<@RP15^o_*iEeo(07Nu<)hSQ-deB;%5}?$k1c*~qD5W-Kp_GC{%e+n@v_dJ|Q7EOX*A;(Us%JgT06xHDfSc`ZU^rnLpgCcC(?W-*5d+5+{QzRYnJsBe(X37=YJR=hmj*&sCsexW-fYg`Yjr}1vobLN;?hhl5ILM}dC;8EYsH5pu`FST%ISsD6VI|xN@pWW82l_fVgMZ1xC2;D*ajF**am2>aknXM;!F&H<AiO1<%Dg3;e>5~=7jA{aT8a412{yW8d%Q60H9lk2c0y<@Sua<6CO0i_^~>n*ypt3%UU>L8=yNAV^iG3nHT_f6<J8M`n$?6rZX`B;uMw5juqI-X2(jrWwYZaEL%C3CK`n;TX!Y~KyziVO>q-vVgN*Jd$VKDj%!L!6#ue1p$$#9Iyn?ux8ft_M7`1g7M)fM3}<2h<a38U9|g3mPKfXCUeiMzL96IP3F1O&R(W`{Plk}20C1hK4e&LvFhI3%PkXu(wl~F1_O_Kn;=wRmW;Jryz3Tb>F<bIPK5dVMS)8y95P8{5X^ft2E9b1362q$=-&Kzo0L_^go8l(U!~mdZf~UnrESo(^?en+biQ0CELwMe@*@FlnuliVz%1Hr?>Ly@I+(IeuB84scbvqz{?RG!_)0r3mG(Ym7F<4snpzS&n1Ayj7{+1k;zREB9Dc%V=B)Yf*xX#1?pvv1aKryvpU{p7OZb{u%4(%+8n-H_W4RQdMGcf>$6Se_bY$a2ApFInu;nLzJ>}<-l;@eb*DU{wgMTOFchu0E@@|VYJ%GKZWnr8W&i2=}^u)Qg6;!F&H>r4!Q?Mw`SS>1&A_FLUdHpNY{z0Ck^?L6q(ZnOa~ov;l+b!>mjeBD+AAf{2FG#u3mrI9$-Rt{vYQ3fSS%b!mdKwFL^XK&kM`+HsRR(^R(<rnQ7s}q`u&9d2H^=@?%Tg(aD0K=IW0Hm^c(Du6Z1i*E|HozX!>LlDTi+8eHcQb}fag#XK*FdZotCRI^H)8;pZpHu*)5;QNJ+BkC0q%2cIj-+L#)FdC<u#3_aC-uP=1h!DaT8}^032sx04!%>01Rhh05oS}Y>JyW69b?W><3uR!~hu1!~kg3P57d=toTUv>4j2W)eEKZ!*`){qoPdd;uhP3660#c_vOO*04?f(TSZ6jRX1VL2+SsJ7SLtR0k#vi0cLd*7UINgxn^^j^G$J+c5UU5q_-_$zA_88a`Mmd+Pz;GU%rTl_}~`S0A*;*AALC!17K7)VfE&O?M(|ECu{>yiNlmqBC?lXP*=i(Qo_qtPUM<1F#xVJF#xtRF#x7RtN^+*F*e0bw#rEXTxVhcY-eHsOlM*M@Z2W0jI40NHo$cz2Eca0Ho$7-;*Qs-`IcXhF6eJLWaXLCL-L!aJ<AE(0K*B}0Ax)0TlV9GZGcnVgqUyl7D_kSEME29TrPPNW%9mOd{MsbSe?+?W?J#lNU>R+gh!o;u_<oiObmeQgl&NBlDYuX3EKdK4*M75z2)L=j_cmW0K2*gba?D#vw0aPn@s`#vf2G{!ZrXQcm9^XoUjcLr^t#g28$E6H^ohyunlmWunj<wSuYS#2KM;4mpE1@bn%*2(Oj|gR(`SE?H7PBf@`2V6Jt}{q`$Tua%kQE7Jw&S4@!oFH#?lau7x!1#g-Kx{l?29M(oD(TJdokb_%6PG2a$vdEQni#Td08MIdo`#2DNu6iUx<!Ztv2CdQ_?$($B_6j5lS{9-v11AwkNo_4oW9x(<FX;vp=9d``{Sne9SzZN>>5rgcPW3~*dxAKTFCLXT`oj8`Jl;|-lJ}Uo=Lh1Ot5d#?g9&~IcYy)7zdQcRBJw9&BwrvMmM3hGiE;bcn1u&h70f4gf0`=xhj7@QqULG+hSGR2C&{KBU${E?%*Agbe!I>DF;wHO1V)XYoVH;qb@`%yj;e>5~_LN7AI0;VJ1~_pOJScTq%$D@lYoq+4I}>A5+$2oY4P0kp0Bna?0ZfNj0d$90ZHk*X#0ntRhc~;^GT2rQP5;UxMyCO;)k%nY%OeK;lSZL*f0aiKQ0C2)#=tLb0`)JORdlDLrB!r~)mt7h$Y>sg(lz#5)^s&zVr*LI+;U~|)h4i&6V3UQM~ob>w>)BWcGBvE7CNsLUzDpeF#zad=5NVAn-yQrfw_g!@a3|5{}oNJ;-iI5dBh;Fdi!my!(xTf7N@9C8k_hQN@J}qt7u;Qx}9b|zFge#+_1gbUo{7BHZ62s+Yap|a=aTLOz$;7OoUdQ7CPk-qdnPLvt?BFEsq$q(0Q%+cn3N5qbM^meG&1Mg}36Ph0fyxL~hHr;tThT@`ynTowrbWF8vn`Y<EKfnC^zOzZN>zoBh?l@Lf)fpj#d>h_QHWd^g0rt(>f=6Se`G`vdK-g^n^Y08VuiTFkZbh{4OzV|DTs=CI<U7~QmcA3d<kBL*#W$|DBph2;?=vf*~y4z$oIj~E1uY}*c$kSLEBJZZhQ9lnYoWwYrvZ&$SS>mD-uYoYU4o#Zq*VH*G`<Zo&3Dvua33!RApu${0CFrA69zZN>`s<MbOA%)*S)W@&lTVD$uWnus<cU1uxU5^+5jjnY9o}8fTX&=gEd)jBYtIGOX=&0%}Ky$+OqPWRXtP{X-!uI-F=qO<upmg2<h`{}|a@N;EM+w^ix9JfBAWl*9pr>@+SYHbrWnwIfo46MRKvd=SwDAcf3jwARwgI|(QLL|pjxsUU*FxvKp7v|$=V=$|rv8@2J4hKcJTyHmI=pOlY%e8judjv9IUY2dqN=k1Im(X*rCC&=G>*nDY)N15Lg^Sz*j`@?owL2!F)n6V!cP5tPunSW>{VwYA5YsU<K;oa9&g!fnjm(s`d7!tgSP2RjP<q9k(;n6ZnBpteehn+HL#tDvAz~M+myyxBdtb2`1bVy;syMgEx!UorZhU=Zo>Ln=qT1{eJykp>$E6t;)Lz>wa|HefW82lxBOx_69b?*6JvcXbd-s){`yn-$P09MYxAIl8}4nOITK@1+{Bp}0HpML&`tiN2c>#=p_C%sg;Hu^7fLC~G`&EJ2L^8?%^8oUjRC7njP<q9(IW=HbtcC8TIeWGe0?o+&hVflmX9)MbBNXYTIgJ}B{6HuLOLrvd!ZD|x=<RwX%|Z4o{T~%p*}u9w9rwLa)5DHp_ICKmM~utD@&Ls%5@h?V{eQ?DJK6@e$kz<y(n%n^oRj)orwVuGso(LF!F76LTgfmSS^a1Y?YG&xX#1?*v`ZNn9jriD6O3rQ6|pB0C+Gk3>-Q|8d!D{0O)?S3^XTfFN&KuVH@B$VH;q%*)hOy!ZtuVdc;_?&~d^xz;VJhz<Lzx1TbF3IswF;_h!>C=CL}Vy1}+Oxp;3@CzoVVtCLGkrq#(M_0b3Dl3{2oCsexqF97+1rj$ZyR(zM1OIFdOpB}5|OD>bu$sNl*F#zHeSx8?JV9I8bXJU17zm{Acl(-#RIbQ|0vf1&@nynl<3Er~Vv<b92xde_EN{P?5m2(M$o}x77i8C<(t`oKawlgsRrZX`Bx-&5r#Z8=v0dSp(0T8FiitiAmXWN08&TDmYaPPd?Na*g({%+~4PN;de&6bF{;mxL=o!kU~#|hg2$8G|^a$P5YI7Ooj+MKYxC~o3R41nWI41l$d6(1$LXIVlXU(J?>s|#B>6k*xk?8A$l)k!FS73&1hor$q1ZsLS(fa~Uq08|O|w@lg*no_#hn=N7ew@}K3vL(!+^|>X?p~Lw0prgAd#v;nZnHT`qnHT{3E#ArLU&^+D;RbyGr5)j-xQR0{0FHZN04!%>01Rhh05oS}EQ*_);m!W)Dw-|#*J^Vcprhq9(44Tnh%zCU+`y&LnStGhDcv;nv*O!d?>ucb5sA~b0|g(uPs2uA_%zUXROO@qx?AThTIe_v1K>Ku3Sc`E17KD+A*M!k69|=5>%8^XSBcVWx%nF_K02bFLMiulw#POZ06swZR=3UrI8N9GSWegm80RT#x|&<(Euu`GX%)Taal$sha>6!1EQM8m(cKecQQRapi>JliEt@^IGcf?BGcf=n=Pjhk`do!AJJDhuv`38j0HLtA)yXDjqEH&E@U=a*d8#jz=G4wYX<M`sFc1Y~#Ya)mZOd`xa18rVG`D@d*%YNYtNdcPbsj(nIr^3_&A?Vp4*p%Xa>6gp!~hu1!~kg3P2h2E+Pz=YZYY#;H*Cch*VV1_03z3H<;2}{>pXx<Z4v`}7g<OTdp+m^bhpl1w9vWB>V$T{y->=fwcP~jf)zI*ved2f09thu$n-ki>}-=0wgFak6L`CSY~`#Nbh}VWpJKcBSYxlP9ExlnTRCff%@z&N)6j#C$C(%a$F1`Kwp-@`Ot;Ph=uX&P6gL^=%4BiPUpBjMnv)oy<(8*KHk8e7uUqE<+*7=hMINlx$)Ae4UZB>UiLr<>d6%u6$@_y9Ukn;&VgM|+&I6#(Q8Un}=pZ1%@|seDfz~X)Sni1d5U0rMgqG90P|CxIH+#~)^eMksPS^(E@zsOoly+M=Nb$#;O_2O9lzugcJ?NRv!~mcdwg=_K#u8?d`(<?!_3IETfXrhRJ$HAA)uM%tTjv2>hgbn@vWpF@*2)snq`Pc3mD6pH(ay5ly(jJB^|=kh&0`yv0_D>(D0;8D38WPiH{q+=Y&Ri8IAI%LIAI&0xpm$m%EXx%0N0rq0Na@u0MnTm0Nt4wi{d79o-uHpi2<;ki2;zEv6Vxev|||*d;ToTpg|oQ+YV&DJ+^WNk6_+xdPFE;dl6+qnOOtWxqb~CCu{>OCu{=@x6T77J=zz=P1dmDBS`7Bl{0RfBKuJ>Vd6HJQUa`OJ5Yf8+G(b-QF+9m5q!5g89Y~7os3g@v@eRAI1>ZlIuiq6I}-zd?rI)%cV}X(zrM=gg;Hvk`L>uEETd3LsRpZ)u?V&Hpp!%`FVN&dtQjEf$kWc{o)`ebnHT`gJu%i_pSx>yLT|a^CJcfbEQ3an;wDfnxIALSfOEn&z&Yg+18cOn2_*ZJM~ttQdSOfI7g$>2%a%uskkQK{2L9h$*s@VaLW5>8+&T|{45`Nek$&C4+~pC2BJbUs9f@<wBSw^~Gcf?-6nV4zGo6V6(4C0^&{}!K=&{erBL?<+dBh++YWpq+RWYpiA_^n=wUs?5>{{{l@2%d0#-izFOKw8TBSt@QiVCG6ViZc_SiC+!<ZYcoDWUddP2+2H-#Ychi;Slwh`{bW9hS=@2AP1bujM-B+3eoaGow6WbS`bJPDm(wtWKzcw(Unnc{mee5oPj}M~qH%L!p#NIIHMBxXdx71T<Um^}*GIe?g#<-2^h-9v^iY2^2RWTCKVXok^{tDcyO?W|PIY$}g4^wgJXd9x-|ttUO}Swx~Q}H0qLAozUT+Tp!1-c25idbhN&ueeodE05!M^u$_qkKy|rmpu2V6qJ_>a23n(FN-F@o-3<_a?OE<{>pTD!#H3R_+4flUvlF%fmRsimj9DHr8liFC+xAs*DZp_i2EcMA2EcG820(k7ZSCxJw$_6#Zhs1}-8v6oIuipRjA?a}bM8zGfIFK-PK=FtZPd{2v^-)oLVIj}g~9gYOC}1~@3Pq_{<636Gn*w0_Yk-2EwyjT-uA~mF#sYhb^%u3KFIBhIVyv;Q64cu!z|awjqNX#W|hk$1{WlcMGpC=`**V^Ep#ILUjuQ9RsmvK{Za}roQVO@o49aN+@y&M0j_&u0FVw;fGD6}{Q|%pwJE)?dtv|}Ukkt$tOq4Z>w3`pHH#B)=*;6;&UNcN0BTNq&_jXGWnefH1Ax*so@GZA{2Da?Us9%lHT9GRK)A67-Oa7@CdEy*Y99k|Yzwg5IuC$b{Q@BTJSdvsSDgS*KBxdO@UO?12wZ>M?9RlP6gP2C41hRA(}Rxfo)`erJuv_}4Lt?)_oy=qKqS!h&Jl3;cs=@jDi`)xfrZkjAUUf5Pg4v$07g#v#Ttr%2N>?K4G<lEGzQ70-K0Ns!g`y5wG{&okX<pQoUmrLBz*ar(&stui2)GHXg>yqGcf?7!yZo?$71*(Ge_Y<3i_++EI?%NC}Tv_`5=EKn&vT(gS&@;eG~%^KsO+-*y;Cpv!8f8vrxM4+uj1?CuPO<*FxF={W?uLI?H>@MX#RH0OAx~lOFw}&MW}KnHT_V@3MsS?CRYBdGY@I*nou#BP?mFV}S5llRh42VgT@PT!8IN3;<dzd(bS0V&EsmP3E+4B#2&iA;4bOB8S?ZYZjoNZsEw)xE?V8BG?}fN@J(8w{1Ga3ZTEY9FH*R@)F+cec{4b+WoP}p{>=nez_4sg$uc}e|?ZCiEw<7|8$)4EYCWH3-2?Wi2*=-u0EgaF*R@mI8N9GSZ<vMFrA435R2VxNv($K&Hh?p6-q<-uo$PhwhH+GbZ25rikmnS10YV3)k)6vxu*az*er4`y$HP76p>JH3&4Gk&kJuFvlk#vkwwlWqIr15!li`^?|f$A!dMD9h8{GQ<h}(Md)Ue$5dXD)p?TOTn?2~f;xV`&DQilob)hu+XctOjH4lsNOY`u;g_yV&IW%{zT-eEQ@FG({*5@Uf)0r3m+dVM=xRv%SRFg6neuly>z;z}DKx}W@4(FY(9x(vIgKrt5ITK@2+=N>d182-pfHj*b{d&w4N*_9UYSp7kb~js6HSoFR7t5I#05M`(0V4N(kmE8w*Xrbu&cD1KM9tgQKGfgZ1?YWS@j=9};yZXNPXTyZ_863vYz64f#F!K}*-xP~`eqkO3FqGhm~Nd1&>t1@nM9d569XV(+6Vb7+*<aQdY5Hy=NN?xvp(as$cY_2k44V;@(c<P*YkKQ$Jn<}I@(#bwJEbW3Z-<A?gd!R!~h6gh0;i1Rh^v_H=&w|0h(WV(3m6L#&_i0c*<tCK6QOODQ@C~ZGh{9ZGgS+C;+J|kAdz?j7bZf`}la|C_LLDhnKctkrVcDh!wzah!sF{h}ERH$tYY%m7d4;7)=m&p)~Sy6iQ>$ycRi|lo2~to8oh~0PD6wDP5Ra0cfi1LHFa<c>w2C)mebB*eU?^K>YcelA#8^T$Tb{XJP<shgbo`DQaFZ?hwk}#y(MJ7JxWKs{ru62c6SBF#x!?_BK#V`xfAF>pTG1zW~cUF#x#SC}T8dVoZvgtX?*|AGgi}pm$yYXi?``$o?smHX5#ZPznZH6YfU)Fs}z!kY%%ToVL|TT*%nP1-QL%VR&+!Qvezj9Ru_O(kzR5mR2W=cXtcNxckn;0GLE+8sI9}gYvvxD5V3axo}<jXqeKNO3U`xB45h(*uwAhiY;;m%!L#&npP+4EQeSD@DNsh!L6gGr8TJ!a`g3itWI(|ZgEyu_;T2GSk$)h4awJe(t8{KxGme-F$;R(LZVKdLh0(x#F&5m>6z*UnpEkz1}I(YK_?Yr3-A?w7eFiUve|=@h8}cmCu{>ytizO!{#Gs=q@fw;#Qb}fe%uoSU^&DJAjVeNY<iUYAcwE1xNYD#69XXIZN*0!w0jGHsuW>aEw|1Cpp4aPfND_%plnYwK<y)s@x0E&0HBhO$9T3AwgDn8P3hPE)|wErXjny0vIM-hlVm}2Vff`PtCLArcZ-}H^yk?HxbOBso^))ptxe&$_bI?|CI&zp3oE`!tf)oK%oNWkz;Y%Az}UlzZ&Dn`cRA>^V|Bt^*t9(s>-1^1$G(Qaw#Vio<I-dBC~7N*HgLsR%?az}`Zxl~3EKdDHoNx|%d${9;#uATP=DNm(#iNO0C_i_rGI_g4P0kp0BmPs08D3M0FZj%73*K2a{;lVD;G9O_<0-JS1-xHSDeB?bL+fGaTB-B10ZC#0L!iO00=;x26!sdEJV+h>tpW0r#JhnmeaNYKF_mI^vqmH{zG}h7}VUg$QhS<+s(jqPYi&*o6iejedQ5@s)@_Ok*3t;`j`-ca&Z^C=sDIegA`udW0B&{!~i%nMlcW|Y;}?oH~L!!rG~u$OaqG?x@DI~3<{Pti<}(dT^=#Ums{*XsZwk%9Fw;a4?200@ECKv<q?BG$k*qEI+M3hI=C(_z#iohBRf6HBgP=<xomdlD$g9$xiRygeecSJo%^2xaLwXD^RMEp{^>97St9v{)k#d;w>+f{vaxposGO%oCJVUPsEG=9PYi&V6RrFLWBVFtt8n4h_<R%q3(bQ*7(xZW-Z%zO>mog3?Clmgu|3~npmm<-yxCE<ecB%D^ieQd(vkg|E#r4{d0}8XVH*Gq<MlY*nHZDeCZ}*A??Ocu@&|<riQp_;$hAbdKK@$8n+rQF?N$Ne6j{G~ok>p_V<1xuv{|^22di>@95!7~+3dNTi2*>qgJ=1A*c-@V9N*={je4d<PAB947GO9N1E4z-V^Z9tm+Rx4A0Pv9ihN$E{#ve&d+)1qVbp$k#OUqr%7v67u*jh~^kc=>Tfc=18yjcEN4t;0g~UylM-0l+mg{2*xD_spqtVOtaeJPzt@udEQ$7&Da_c;RI7O|Df#Ye?DUjjk76Q7TS%4TUw#TxK&cpzS-|5Y6bSbx2&?w$uub|O$`z^rig$o<3ZjqCNKZiG)Nb~ZDK_TCAecbkRCI$eNIXx)7YHg1-s!CWmk`-O9kF#x0aaJ2=(C39Xw`mofZ+GiFfa6RIfHle^Mx&LY)d`iNp0c;&S>+KU9?ve17_r4qc}i;t2R{u&dECl{5$xsqn9|2j*;_h&S-&(IYT3$Z^sTac-@ZB=9;01nVgPI`QUlXHF#rg$`-iYWaT6zO16=pS0N6AXH!!ctNdfdnG4O*Z6K7%o+*jAf0LMKs0PrL{3xOHiv&1;pBgUY($<!kT0Hs~70b-7}f#FOH0D8!Jj1vu9D9y*uLMd{-P>K%QUNNd=7fLBgeF|`!9x(tm&W3?-ZlRQtD$Qd=%HLjq>(+Sy+nE>ubE||3042#h3#Cb~2c-h&Qvlj(cov#PHIvS3WiLQ;>%2j6ldeY$fSmlog|VFUhygIBu8#rQnq{-81NV9szOArj7GoE-qzFx+G-^!O$Ac)7Xa|ph%3cN7O@({_!j*+BDO2=lP-==Q69a%oB#!|~T^E45qOSppxEaXb6fS%o+VD05`}SLac?%bElcVe7L6nJG=K=73UjQCUOzDkNG`j)Z08@IAxdzBSKOU4M@4F2w_rw4g?uh}=&hp+;*17iroLji?p`MWUmO>rF=LLpRCdQz+Njrs7QvGfL_GnK5<|tgqW%@3go%5rX$^h4y7yx@K1|DD@#lQn}Cu|Q|=(u$r0NvCJu${0C5U0o@=NVLmEC40AOlc>*(qmA8sqAf-VeJBtHsL{uN47e7h<tlJ3(>U}Ib_1Mve}J$1v7tZ&cql*nYbqgz~L6fK%62|dI^`i!$2qPSpdObPXVqoF#ss+<3XS4Obh_(err7<Z=Hz&K+P&sN;Jng2BtGH0Qy_F@Dc*>79b{U_bfDZ^FfaEaO*sPF$x#v=ucfA4~m;O69a(v>H_dM;6Ztz@@8Kig1p(WBkw7c#=@JU0F*)Vdhqf(3lJtNlyc>~3lJ$*DCGjRY&Q3lJ}>ypZ=sZ%Evplf8durdNUd&>bBP*X1?abOAr}v)0QY&z65>W%@m;*t!iCw{-U>jEE-w(Nl4Y~wNmMSx&)Nkb>DfDn`Dw*>u<|S%5609}fOVHCJuwYND?oc*vn7uU$CMJHHfI5LZ>AJStZ*T5UdwxXIO|q?ha=^^J-D~60CN{Eq%W-=F$Tp=&YcCgZk-3PpTdPFw#IV`(BHy^)Q%b!IT@lAE<E_%g;FATdjTkA>{)i3g$sG#-Mav17cPuK-h~S(HGj(9#wc7?CwyD)1vu`B0kGb}g=caZUVz>T7m~tyP66(yTsXE{=K;*AqGkZyt@8%OO?Kr%ZYm0;U(9m>=B-@V;}lsFhI^h{HaoWFvL@u|t(U!}DBx>`X~UTq0BuZ*9D;4zD8QM83-`O+69ZuE?t>g}C03x+$qrL)+hh69cRU4HZk-1Zr>GTxo`;@=yB%-#chhH)lPUW)Tkgx%MFF}Kwg<&coUjdW-4g>KPEjjBJeuzHIB^^brCd5$op34nTAh&deRct+Gcf>$dtv}IXJQPBn>Z5#;5ZWlU^x>5V9dgWdo}mO7!)_zg$qeWzq<hI6fTTZyShFG2%%<6%3kk6X+*;;l#cD57yy&|E(7GY`4^o;0&hdVZk-1}h|DlBorwYPUH%GapQmjAv!(zv&G0Nd#QPxcoXKsGlPTVD3J~5u(*W0F#{dyD%K%%u4K%mT8x%L0+bVkHNR}%TVsPGBfZ?7P0MX*+LRzI4E~IVKeG0JL69Ztpg$oJNDqOe@kt<%0sKRNHgYsy$U{{Qb!i6NLE+6D*m(_ic=_mF0AQN(Q3Z>!g!iB`mHY+}){4GnE1yN57fbE2BfcZXUZx=o4y~vAJ@E&8*aowvv>0aUWn4D7YZEUT=h3l)jYDx!9rwc&E5K|g+O!+_nBUX<G9nF~-gD4YcVgS(g(BIO(F0uw_=uv>LC#rz<wH`GP%~&>@%k#3Pq|z3)Y~2algW@KqTNBPVE{!)k#_2s~%Lw3STI9^HPOS*T!n<~wW1zHk3UGSi!te3PTsWWM)_DNUnHYoOCaZAayk`|Iq-WK#Jw}C<z6#LJW5q|~r+o@Qqeu@*;?h%q;nsNobYk(ha20Cd7;)R5Lh0V4TpyDxHg*|<W)z-<zCC8kNqkw^TQaKNWniAdg>-o<T!@ohxNwqNyF6$<rd%IWTC8wk2zMq10F}QD<XA5YM_R}Cvf1P=6fXRFau<N&$EK9mC=18gDRfkRLB(A2Y2-_{R}drkd2El7uv@N=qivnA4M5RQ4@$Fe%b<L{6SfD%O{$xKQ~m61;H#Tx;44pPfGU8Rmco?f`Zx;w7A}mSdkPoQu<w~=jPBNX0L_^ggW@J`od-amxM#U*%tC2Qy!I5Jxpm&4xQScm0UY<l09fvc0Wh420nl!F#Gu+kv*L>ie+m~48sxqOh=p$pmWs^f`gp9j7cR`=jB<TEqAbfJMz($yE{sB2<@%VGnB9)mpx*XV04fK1mPuZC8H4m|1LJkVHUP=Q1vpOF23Stm1|S1<8fc?(VgK?e4SZ>f2FMQd-tuhPy|?|#braCOlrjTkZu#>YCEPt|BM+$n?Jd{GbR{laNcP+{rD6SE9x>=MF?s>Wc+etKPN_U%^e0ZyD!_K@Jb<~&^)c5)<>HQL)NV~k7F)SK=4tlWvFdlaCkDW9CI&!rCdQz+NiR=n5tgGorG>0f9x=Xhm*&DwO?MyUPSs*>Hi<mt5u@`0J_-=0XqGYBEsq%V_uN)|of_{JIb1TlPXT5t*T<w`%t9$0m#hgRkH<3#z~j6JCCS%T4pleG^)Zb{PoZ?&Q@L<_?~?|22HXaCZS$&Aqo^0)dpj~f@m3Gozn2gLW0Xe>qJppOvFJUw&I7=mE5H{@Zh*KwFLL{WBz^(zWtu4^iSL@ySSL@pK8}g&gl&NKmh0mv<hThQ^truUA0xz??Xi4YbrVRzDqP5gQMo>DL|K>%DdSVFkE3o*;X-=I7A_<)qi|uwm@_c|wp-@`#Qw6a%`?#+1&B3KC?)*ETuA@%Qz(rMJWm0J6Se^ms9v%4$t?qj2T%KTS}^HrI1>Zl<0%2erC9N`$qM;TCWMqfnZ0mf<KO1O@E5Azz@6p#IBdGwEWjk?!$8DR+3a{k<@%U%k58dA|9KZm`+O=FLa0SfG}2qHkE4&=69a(W6yAnLFV<y%#&@2!(Pii#p#SxS=-mPwXJP;lsB#R9qw8aUNY7u}q0>T#=OhCpm=@s6<}pC%^lN}PH3Os<KA!eoN?jZHuDc9Ox6T9TPT1}gH*vx?K%AmkfbE2BfO!;g2heH3E`TZukAJbR6Se{Nt8N4U;kjOb;Y<vG=1h!EaT8}^0GugV2(YGPA;4IA!~n?Iemn*l-en2n&)%}x9EP%llOD4ETFm#dgkS#?j}bwrdY=H>3EKeE3EKdD==!)*++-@&2_VbUO-D|toK=80MbjG<!&2ABo#H0v6v86dXCW-|vz7A_F?Gv%p&&*ftZ@aaL21&hHlhHhEBY9KuDj(=;uNj&C(S)EI>k-g69eGv!iD+4e!SVF)t^?zXwJmwM43Fz2bo;K>%ENu`xY+De{OvjpgR+zQ{1HQLRif8@fLuDN>57(k+Ot`P+@=VrowOmt}`(JcyaL8?$~g<{7JuWp)~t=yxBaiC=&zVG+o>QpehS6df~#T^r0)0PH~f=i#q@=i-&==X4zZrdTs%lGch{FP23X$AggRyNGR=F2pfX{Tm$V@36)N9lh!P?V|z3`r2!D==4t6lRF;q$BV`FQN##OfILi`J4W_VV<NaY9=x2GeWAZv-8{pn&7ht<}9zbmTTY&C_ZGdQ8ujwVY)LeKeQ!@&%Mv;ZIklm{QjV9~@aAyi(_v|7I@7Kqv0OK~Fm#@r|&kKg-E|i}04vQQTcivfkG21Cih_&I(zB~L=D9x^@_A$VA!ZyHMins&l>or?aH~th#*FCdPO3{(!&nNz{tSM%YrS_%s`z^p1hh*S569a%7cF#gmr=>QvEv^;crQ(p!%cYg`^5@erc^4q|*(m_Uv`i^&c73uh-E0dNhS679!cN2N@(a3?deE;FQUU0@V>;-YX)%5=9Lt&#f@ZcnG+Q*KhhAZ={9^CIg*+0EQ2=V(`%kFRv<q<E69Zts>dXQ#$wM+QNcS-iYulTBXkyl`f#cSB0Bg=dDIwpp{35=HjS1>uu0kn2bWQ;<wT}T_;|f5)uBY7(A<PDjdtw0Wwr2U0*}IR&q4z`~j1~{pFNaPFw*X{g7l3EN0>s?1)TV7u;leX%<mHW`W_#Ieg5=8*Qi0r3oAAR^D5aiup_H=Kg$oIDER>GHm7;;>gzZjo6K7%ooOKFeMDLd+qz-K%jB>B#cu-Zf5JvIRw*dL?z5K~|i!6*Y?@WwNag*MxUpDm{EwxECUZ?!Yoc$J{&&TJ5&S~5FW#i6y2~nM`6@a4t1)zem38TE2*^<hG&nmy55K94KDiun}CG~mPR9Lb)2^TvP1K`YF2&1ygD8O(g20(KrMyI&RF0v4jU1Z^=GKslxQvl>Czi7|(X75Gs_yWW!G8b-&GnCE#dL9k~af&Rp33h2#(VN8iLMi#_xBSW6-E2uZ|5G-5yiV8#ph<fH_ETixCKI+0M#AYXgEnVkbc&m>LIzIXg|NPyi2*=K_5!q7xv&vcV8Te$Dw|C{R5>rC9hLJ!c8{g@B8lc12Dt3$28ai_2Bur*0dyy9cZ!?zJqmE0unj=_!Sai^h_)PwTbe#Eym}NaTtqAv!fu=*8;bDpD1>pz;w41vpF$Wxo2vk{`YOO`g$rqzyKVuRTjzC(n~bMWx~YX#fUod~0kXUcK!AwXgU}sw;UYrj6oAN_0*t3{A$7uvEac(2a3OneM*+4oF#u@Q>Q(1u+4^PifV&HDX`p3bueVUjt6y0{9@i{#u)Mn!AAvoOjfusJOxbK6K4t+Z<m_3v#xI-AZF!-TOX*vFL6O}83}<2h<R{)+`Z>H-CzE?Q@9pIJYZqYL=Ho%@H01+zqD-Fk6yUtw=Y?Xpg$pMg%1kL&PK67JXl;d3yt7$=I6;L{e2r58YNvTxEazJQDuH=g?7+7G)V1=o6!Wyyo){0-FB2W@i-?IT+~rSJFI+eg?6>@ap7aJHrk15PVUFec_^U_m>*Gmjf?0sCXuAM*Y88NTgvS5{9!%+^jzR$_S71s9RRIb>yuK+N<hXl`K`OcF7~Kimo#G~|T-;4Ai!FnqZg;sdnVqfjv|oQ<1EIXgLIOjJMyBp&D|_4M++2XsmJf1NYcJQw6!|I_cd-LTxwwlyn#1R1(75<502x9a^dS+)gOcVs3P4&(`I9(BJ};P7!{>$a53h}y5f8b@!i><0M#gjRg|LXmqLJz0Ubt|Of9fS9KUq&{0AX%R?f4?QJYo#){ci#2u;oEFjjTK<t)6@NMW@)FfJM~nG(hZ|zhx0(X2KScTm>Lt%7pPCQ7E0yEZ4_lo>eaH#@B<|gynP;jU0RJTpy1(|F>}A7{{3y0CX2Dzo0*Xr~O_^OjxJdzJJllxAYh^$1a;qI$hyHYMfbW4^oK>7gChCa3Qkt7Jy*D0`NwmX*+QUW=qoA%EcX*Fx%$^c~Y)SzWVI50NjT9PpFn`O23LbRwtBsE{_=fds`~MXuEJ>zj2BRVWh&%@{4uLQyOvP&F6(pDO`x0D_lsdSh=|CF;@#0b{@Un0`yTX?(&~!xwz|JpY!qyY)Q|uG1<HxWQAKe_JslBKUwH`&$6OU?G?lZe6HD&_Q0!98b#Ut+|p^lUY0PbVHd)pEXyNCpJSBk<4)o0LfD|Jh6y7~xDYld*yfKL{G<TwRxXU)RJkyFS-CJvHVdWX(fhp6rKnuo_4f8<{X(2*_x)H8SC;Ez?nla%NpIZ=+nwSjyIh&%0PgFP-QIo5l?kz7g$pSFQ7-Q2(^9w)U$$J_H6B*IgrwNqLRiFnxwxZPaxaA4XO!#XcvZ7-VWaXup_E8CpKKa`l`E6RKA8(itS%RK?W|ia?qZESdzCTb6nSr3e5Usl;I_hrjnbV@0p=(Vx^yHf54x1o*`olL`alNa6qO}hv=%g_i-<#iOU#1uh|wrr@swX|(#;LTw`c|EZ@E5>>D3AsQc<K_A2;fO7A_oXlt&C+3Cr~{23xtfYZ2S!;;zvPsqAfENO}X~RxZquD%ZzEJ+4AnR;OGaQ;h8?OW3${DnRez!k5A%@AD`2eEb2pQu*VH{Q&WaeuTjf5TEGB3jP78-SFq*{s06OtUqyEKR|q<pZJd-Ae{blul)nedwvS}`~dy=yHd#?AR@c{tmzMM<KO%_>OTPCAg_T%5Z)_bkgshZyS@IT|NH@B;Le}N#~&cR?D5y0MIl<zkxyHXXF1`p_tlzG4&>(m{Qx+L&A|F1+XO^-&f_s641c0a{{UfpF31F2B)e99?f&=8<_{1z>1`Tx#kgwTDC(4y&7PNQCe1QwN`Cz(bbx&{DDffd)t?M{8+oG!jU-;pGPu`lTGKcy=k?c)9I<A0pnyvE*Wx1#Z&W9()f<Jn`KiSD12B!*GN$<7F*SdHMks>6w(;)c1>!GWvt`4hc{EEyef+ZJLl72rkAU<3eIN7#L=Wy?Iv&~*W#%b>q?;=sj>md_DSZg{=<j17tMPN^_yf%KcVU4app%H9KcRWWYNF%b^LGo3A7Il0Rf7`hbFK!xF>-$_*gwFDntvXx2dxKR(-FV3wMQQpHTZW;`yXI@LRml~5ksW!_(bc9FdDV)N3#%vbWFz{<ZBzCr>r+>5n|(w%3AdPD?c7CGM}HiEI+`Y`JyPL-N(9G57J|{zcwb#-+AIcz@|&8|AhQ0Q_9D`R|_;=8VBf4Le%J2q*Dlbcv`9lO>b0wKY!9H{s7^pwqFqzTkBpg&=<Ak&+lIoZhe0LI-Y8l{<W7A9qsGoqe0u(I6-u@uS&H(zkMY^{U_94`(=kq&$dVE<WjV1Kfjb-YD10pSAJZA<63(S5TN|(PY4~9I=R&Cp$eb?-Z@Oi!==*Ipbr-OBf>7_gdWX8oZDkMsF?A-n&l!aOvmlCFc3fks&O>vx#Vm67n^)-4N6Oy{ku_@l>ZPi1yJYcccU%|?Du)~wfm55d<0O&=V(y+v<xrMM(uf)^^l06S*TDYb#lo_y~hi*1_j9cClp}v0udSbUd@s(JI!Ak&Y#jR_peV=dZQweuk_0$lWQ&0LFugRjT)Pje{I8<B$4<}I=LDel#s>ObZ|S=%%^=5;IBa=3;vFy{{cGr+M*-I$X>6$wuS3{(y@Pl_)OQcG|V8+(kNNwSsGQXf91y^a`^9phCcwkv48E4LmceikHSB|*L1oIpu^`c9f#n_zZ*&Z0EhISEr3MXSF=3S(lQ+nB`|;W+@VU*J50x=xXU>L$fUob<C3;`HSHxw<X6BRLTJdH7C`iq7l``PuPMc6?9G3|CCbq(++z*Xu`vU#{v=9nEz^M!B>i%zBk&y45z~C%SL=~2`1_6T2f(7e+83PJ=Fea8iMlr`a<C77KJ`=PBf{n(Ut5I59{D>{_y@oj@kY@w_VL#a0-CRWk-zB8l;UM~v(%V`R%>s`ADXX7@AO|cOVN;Pn^Fv=a}D4mdD`CBEt?%BzshD)DZ9P;6Wo6piU)`H%qGI3OaCsO1+b}2*`!}KvG`Y;y{WYLcbm5#U?C2U0N!_B1C2`G`jf2j?9D)&qVdb8o8a0zJ<BtQX7DfQSbs%&X!tvX_Xh}>QYV|TR^##4-a#UUD5c7EGo^GW@1}zblW{Z)q1V%NoQeOYC5$^W_M<<^&cEjsVX=Atej4}zC}z?`*q*2T<aqx81kGRV%X;Y^XW$a%t6AdRz0(^Ntxwe<0i*q$$M*v?n#gF-7~@y!WRv3lcMR(f5T~elqh`)R_X5o@&@iRrq3@0sh+y?)N(U_GjT(a`(~89k?ALT48J}z5kgXxYsOBjBvj6(}!uf0C5nf$HY?9E{GUF0OzmEoOJ4@`ZZFB8wIvUX*zx%SN_WHiRbS#Rh(vwa=7^MH|+ePxm-#vzYfPC)!Wy?ju%dPXWi1;7->QA2YCEW>F{m4*Ugo#g?UyEq$_P+X)m;q03`j#7~s2|M|Z|?6-&Og8)Ut5GlGahaBBJOkQyez^i!-b-Q24&X^bmE@8rXyN!w5vbaZ~Hqg_y@SO#L%DYI7RbU;Vj~%+A^h4*>{@`5+aVbVQ~gc2QK2{&tFkeG87k)8MB$N$<4*1S*RGQ^Rjr(U(@UmUD2gq79|iKT|_J@4eWEoW2CfRFVHyTg^P}{XtbhP2E1=NC@|As%|a>D@oJW^!q!E^;_c+`O5i`hh=*)CNFlkV<Lg=Pjrv-{n_<2V>}H3r(Ye>->nHw8$KP$cuYj*R_7*@B>gzw5U%xB?UrS~E$)C=}QvgLFU(G@vUMapm?QZ+gEOeFCdHK`4b(%2RNUmQ#{nLtcn=m?lo=1c7fOAdQZU3}t8NY2Jf6whtH%8O(H9frk6M73?ecac=?-B5I$}=5bLpsy(^?iHwabJ5iug9M*X8Mz_S(w-3>&fMf`dVL^jz1ly^er@UTCcwLProG1LR+G9Gz;B-uIV66>G9{!ey<#>KP_W)UjB4u>81m-X!!H#Gcrxs*UrP+@O8~F9ba<_v%}W|!fg4qT6i?**U`Xqe2oK4$5)@<jQf?r_j&oM&3hXtFkH?HwbON8{*)+}SMaA2xX#O0aC_*y{M5B>{u9c>{;tPQmF8bMeu^Rg((zMs*mQiQeSh`sPX*myIrdYi)^tQ5-DWzzva83xpt`9E`-+JE>f4`MosVYuN@6}D{i{6ri1e?(<15nt)KL`aU%A4gS-z@(SAX)Q!d?9dHSXlU{3#_T|K(4`w(0etFq-tspZa6_6{TO9ucKMMYFeh_D_UhbzS>ZacK<8EWIDb|M`oC>ppZYGx;?t5E9G&9s?his6npW${Hdv;SyZ}Y{8k8gHO8Mp9NK;AUC6QeDJ$V=c{p0;Q;H<)t1+lWaJ(;wg8TRvq<wll8V?e$DE;!pf7jzD9s3$M*Vo5C$;H3>@{_~+yDvYfvcGivWTgJ`$4}ztFCAZgW%QP&{n8kZ$M~`ZHO8N$JdN??zC9Y_Pm0+V@MUs&j4xqIA9ubtu2;Z){;oMZ{?4*_<nRAUW|2MiCugLa4pK98UjAf2Ow&Q4fzHdHc>ZlVzOZ?J{uiC@&;NqJum0qVwf4SzA<d7z<%=AC^(|k3uIV5Sc6(pGa8vKg7uD(Y_<|=**cYStXpz5AK+{3QT{9g7wsq6-#g8?8K4DtZ`$9C-y82pzj<)xO*d9Gk{t2PE<_{uOo>yN>bC1`2`o&$CjxW5ybbL_+rsI38Hyz)bxE~IAdj4rV(*Jqk{qg4eKM$$zpXv?$pZCfi!umhYf<JfT{h!yjpT>CopGU4Az2E<NOZw>;-2Z;ESwByU{qL8N{S&;<|9*ftKgsz0?|c6Hqk#KA*Xg3;&#m=ORnh*><?xST)c?7I{Ryw^|6Fy7jz2ewKcPJRpNqSn-eCRj`?32YKl(q{P(Q{*|L3;nC(5<|bE)#v$h!Y?ckxrVr~h+B@ce%5A5Z-4|E&5Shxey?RR7zr+&_9h!2b=OoDP}'}}

def natural_key(value):
    return tuple((1, int(t)) if t.isdigit() else (0, t.casefold())
                 for t in re.split(r'(\d+)', str(value)))

def digest_object(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


@lru_cache(maxsize=2)
def processing_versions(reader='fast'):
    from importlib.metadata import version, PackageNotFoundError
    packages=['numpy','scipy','pybaselines','statsmodels']
    if reader=='spectrochempy': packages.append('spectrochempy')
    result={}
    for package in packages:
        try: result[package]=version(package)
        except PackageNotFoundError: result[package]='not installed'
    return result

def spa_from_bytes(data):
    """Read one ordinary OMNIC SPA spectrum, using block pointers, never fixed payload offsets.

    Unsupported layouts, interferograms and Raman axes fail explicitly.
    No transform or implicit percent/fraction conversion is applied.
    """
    if len(data) < 320 or not data.startswith(b'Spectral Data File'):
        raise ValueError('Not a supported OMNIC spectral data file')
    nkeys = struct.unpack_from('<H', data, 294)[0]
    if not 1 <= nkeys <= 2048 or 304 + 16*nkeys > len(data):
        raise ValueError('Invalid SPA key table')
    blocks = {}
    for i in range(nkeys):
        pos = 304 + 16*i
        kind = data[pos]
        offset, length = struct.unpack_from('<II', data, pos+2)
        if kind not in (2, 3):
            continue
        if kind in blocks:
            raise ValueError('Multiple spectra/data headers; expected one SPA spectrum')
        if offset < 304 + 16*nkeys or offset + length > len(data):
            raise ValueError('SPA block lies outside the file or overlaps the key table')
        blocks[kind] = (offset, length)
    if 2 not in blocks or 3 not in blocks or blocks[2][1] < 24:
        raise ValueError('Missing SPA data header or spectrum payload')
    h = blocks[2][0]
    n = struct.unpack_from('<I', data, h+4)[0]
    xcode, ycode = data[h+8], data[h+12]
    first, last = struct.unpack_from('<ff', data, h+16)
    if xcode != 1:
        raise ValueError(f'Unsupported X unit {xcode}; require FTIR wavenumbers in cm^-1')
    if not 5 <= n <= 1_000_000 or blocks[3][1] != n*4:
        raise ValueError('SPA point count does not agree with float32 payload size')
    # Some supplied OMNIC maps include a zero-wavenumber endpoint. Preserve it;
    # matching still uses only the valid overlap with each reference spectrum.
    if not np.isfinite([first, last]).all() or first < 0 or last < 0 or first == last:
        raise ValueError('Invalid wavenumber endpoints')
    y = np.frombuffer(data, dtype='<f4', count=n, offset=blocks[3][0]).astype(float)
    if not np.isfinite(y).all():
        raise ValueError('SPA contains nonfinite intensity values')
    x = np.linspace(first, last, n, dtype=float)
    title = data[30:286].split(b'\0', 1)[0].decode('cp1252', errors='replace')
    return np.column_stack((x, y)), {'x_unit': 'cm^-1', 'y_unit_code': int(ycode),
        'y_label': Y_UNITS.get(ycode, f'Stored intensity (unit code {ycode})'), 'title': title}

def read_text_spectrum(data):
    """Read one spectrum. Reject wide maps to avoid silently losing spectra."""
    rows = []
    for line in data.decode('utf-8-sig', errors='replace').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        fields = re.split(r'[,;\s]+', line)
        if len(fields) < 2:
            continue
        try:
            pair = float(fields[0].strip('"')), float(fields[1].strip('"'))
        except ValueError:
            continue
        if len(fields) != 2:
            raise ValueError('Expected two columns. Export each spectrum as a separate CSV file.')
        rows.append(pair)
    if len(rows) < 5:
        raise ValueError('Expected two numeric columns and at least five points')
    return np.asarray(rows, dtype=float)

def odd_window(requested, size):
    w = min(requested, size if size % 2 else size-1)
    return max(3, w if w % 2 else w-1)

def isolated_spikes(y, threshold):
    """Flag isolated excursions with quiet immediate neighbours using robust noise."""
    result = np.zeros(len(y), dtype=bool)
    if len(y) < 7:
        return result
    curvature = np.diff(y, n=2)
    noise = max(1.4826 * np.median(np.abs(curvature - np.median(curvature))), 1e-10)
    left, right = y[1:-1] - y[:-2], y[1:-1] - y[2:]
    result[1:-1] = ((left * right > 0) & (np.minimum(abs(left), abs(right)) > threshold * noise)
                     & (abs(y[2:] - y[:-2]) < np.maximum(2 * noise, 0.1*np.minimum(abs(left), abs(right)))))
    # Do not interpolate two adjacent flagged points as an isolated defect.
    result &= ~(np.r_[False, result[:-1]] | np.r_[result[1:], False])
    return result

@lru_cache(maxsize=32)
def whittaker_solver(size, strength):
    from scipy.sparse import diags, eye
    from scipy.sparse.linalg import factorized
    difference = diags([np.ones(size-2), -2*np.ones(size-2), np.ones(size-2)],
                       [0, 1, 2], shape=(size-2, size), format='csc')
    return factorized(eye(size, format='csc') + strength * difference.T @ difference)

def smooth_curve(x, y, config):
    from scipy.interpolate import make_smoothing_spline
    from scipy.ndimage import gaussian_filter1d
    method = config.smoothing_method
    if method == 'none':
        return y.copy()
    if method == 'spline':
        return make_smoothing_spline(x, y, lam=config.spline_lambda)(x)
    if method == 'lowess':
        from statsmodels.nonparametric.smoothers_lowess import lowess
        return lowess(y, x, frac=config.lowess_fraction, it=2, is_sorted=True, return_sorted=False)
    if method == 'polynomial':
        return np.polynomial.Polynomial.fit(x, y, min(config.polynomial_order, len(x)-1))(x)
    # Point-window filters use a uniform temporary grid for uneven input.
    grid = np.linspace(x[0], x[-1], len(x))
    values = np.interp(grid, x, y)
    if method == 'savgol':
        smoothed = savgol_filter(values, odd_window(config.smooth_window, len(y)), 2, mode='interp')
    elif method == 'gaussian':
        sigma = config.gaussian_sigma_cm / (grid[1] - grid[0])
        smoothed = gaussian_filter1d(values, sigma=sigma, mode='reflect')
    elif method == 'whittaker':
        smoothed = whittaker_solver(len(y), config.whittaker_lambda)(values)
    else:
        raise ValueError(f'Unknown smoothing method {method}')
    return np.interp(x, grid, smoothed)

def baseline_curve(x, y, config):
    method = config.baseline_method
    if method == 'none':
        return np.zeros_like(y)
    if method == 'polynomial':
        return np.polynomial.Polynomial.fit(x, y, min(config.polynomial_order, len(x)-1))(x)
    if method == 'savgol':
        grid = np.linspace(x[0], x[-1], len(x))
        baseline = savgol_filter(np.interp(grid, x, y), odd_window(config.baseline_window, len(y)), 2)
        return np.interp(x, grid, baseline)
    from pybaselines import Baseline
    fitter = Baseline(x_data=x, assume_sorted=True)
    if method == 'asls':
        baseline, _ = fitter.asls(y, lam=config.baseline_lambda, p=config.baseline_asymmetry)
    elif method == 'airpls':
        baseline, _ = fitter.airpls(y, lam=config.baseline_lambda)
    elif method == 'modpoly':
        baseline, _ = fitter.modpoly(y, poly_order=config.polynomial_order)
    elif method == 'snip':
        baseline, _ = fitter.snip(y, max_half_window=min(config.snip_half_window, (len(y)-1)//2), decreasing=True)
    else:
        raise ValueError(f'Unknown baseline method {method}')
    return baseline


@dataclass(frozen=True)
class MatchConfig:
    minimum: float = 715.0
    maximum: float = 3000.0
    grid_step: float = 4.0
    input_representation: str = 'reflection_percent'
    smoothing_method: str = 'savgol'
    smooth_window: int = 5
    baseline_method: str = 'asls'
    baseline_lambda: float = 100000.0
    baseline_asymmetry: float = 0.01
    baseline_window: int = 101
    spline_lambda: object = None
    lowess_fraction: float = 0.03
    gaussian_sigma_cm: float = 6.0
    whittaker_lambda: float = 10.0
    polynomial_order: int = 2
    snip_half_window: int = 20
    spike_action: str = 'flag'
    spike_sigma: float = 10.0
    max_gap_cm: float = 12.0
    excluded_regions: tuple = ()
    min_input_coverage: float = 0.98
    min_reference_coverage: float = 0.80
    spa_reader: str = 'fast'
    cpu_threads: int = 4
    reference_target_resolution_cm: float | None = None

    def validate(self):
        target = self.reference_target_resolution_cm
        if target is not None and (not np.isfinite(target) or target < NIC4_RESOLUTION_CM):
            raise ValueError('Set the target resolution to None or a value of at least 4 cm⁻¹.')
        if not 0 < self.minimum < self.maximum or self.grid_step <= 0:
            raise ValueError('Use a positive wavenumber interval and grid step.')
        if self.input_representation not in ('reflection_percent', 'reflectance_ratio'):
            raise ValueError('Choose the reflection intensity units used by your acquisition.')
        if self.spa_reader not in ('fast','spectrochempy'):
            raise ValueError('Choose the fast or spectrochempy SPA reader.')
        if self.smoothing_method not in ('savgol','spline','lowess','gaussian','whittaker','polynomial','none'):
            raise ValueError('Unknown smoothing method.')
        if self.baseline_method not in ('asls','airpls','modpoly','snip','polynomial','savgol','none'):
            raise ValueError('Unknown baseline method.')
        if self.spike_action not in ('flag','repair','off') or self.spike_sigma <= 0:
            raise ValueError('Use flag, repair, or off and a positive spike sigma.')
        if not (0 < self.min_input_coverage <= 1 and 0 < self.min_reference_coverage <= 1):
            raise ValueError('Coverage fractions must be greater than zero and at most one.')
        if self.max_gap_cm <= 0 or self.cpu_threads < 1:
            raise ValueError('Use positive gap and CPU thread settings.')
        for window in (self.smooth_window,self.baseline_window):
            if window < 3 or window % 2 == 0:
                raise ValueError('Windows must be odd integers of at least 3.')
        if self.gaussian_sigma_cm <= 0 or self.whittaker_lambda <= 0 or not 0 < self.lowess_fraction <= 1:
            raise ValueError('Invalid smoothing strength.')
        if self.polynomial_order < 0 or self.snip_half_window < 1 or (self.spline_lambda is not None and self.spline_lambda < 0):
            raise ValueError('Invalid curve fitting parameters.')
        if self.baseline_lambda <= 0 or not 0 < self.baseline_asymmetry < 1:
            raise ValueError('Invalid AsLS settings.')
        for lo,hi in self.excluded_regions:
            if lo >= hi:
                raise ValueError('Excluded intervals must be (lower, upper).')
        return self


def check_processing_dependencies(config):
    config.validate()
    if config.baseline_method in ('asls','airpls','modpoly','snip'):
        from pybaselines import Baseline
    if config.smoothing_method == 'lowess':
        from statsmodels.nonparametric.smoothers_lowess import lowess
    if config.spa_reader == 'spectrochempy':
        import spectrochempy
    return True


@lru_cache(maxsize=2)
def nic4_axis(kind='wavelength'):
    item = _EMBEDDED_AXES[kind]
    data = zlib.decompress(base64.b85decode(item['data']))
    if hashlib.sha256(data).hexdigest() != item['sha256']:
        raise ValueError('Embedded NIC4 axis checksum failed.')
    result = np.loadtxt(io.StringIO(data.decode()), skiprows=1)
    if result.shape != (4595,) or not np.isfinite(result).all() or np.any(result <= 0):
        raise ValueError('Invalid original NIC4 axis.')
    result.setflags(write=False)
    return result


# Do not silently turn group/mixture/variety reference names into specific species.
BROAD_LABELS = {'Amphibole','Biotite','Chlorite','Hornblende','Hornblende_Fe','Hornblende_Mg',
                'Limonite','Olivine','Perthite','Psilomelane','Pyroxene','Serpentine',
                'Tourmaline','Ammonio-Illite/Smect','Smaragdite','Nephrite','Uralite'}
DEFAULT_ALIASES = {'Clinochlore_Fe':'Clinochlore', 'Sodium Bicarbonate':'Nahcolite'}


class USGSLibrary:
    """Load the supplied one-column splib07a NIC4 folder or ZIP with exact axes.

    Each reference keeps its original header, measurement type, and filename.
    Bad-band sentinels are NaN; they are never interpolated across long gaps.
    """
    def __init__(self, path, mineral_aliases=None):
        self.path = Path(path).expanduser().resolve()
        aliases = {**DEFAULT_ALIASES, **(mineral_aliases or {})}
        self.records, skipped, source_hashes = [], [], []
        if self.path.is_dir():
            files = sorted((p for p in self.path.rglob('*.txt') if not any(
                part.startswith('.') or part=='__MACOSX' for part in p.relative_to(self.path).parts)), key=natural_key)
            entries = [(str(p.relative_to(self.path)), p.read_bytes()) for p in files]
        elif self.path.suffix.lower()=='.zip' and self.path.is_file():
            with zipfile.ZipFile(self.path) as z:
                names = [n for n in z.namelist() if n.lower().endswith('.txt') and not any(
                    t.startswith('.') or t=='__MACOSX' for t in PurePosixPath(n).parts)]
                if len(names)!=len(set(names)):
                    raise ValueError('Duplicate ZIP member names in reference library.')
                entries = [(n,z.read(n)) for n in sorted(names,key=natural_key)]
        else:
            raise FileNotFoundError(f'No USGS reference folder or ZIP: {self.path}')
        for name, data in progress(entries, desc='Reading USGS references', unit='reference'):
            if 'NIC4' not in name or any(s in name for s in ('Wavelength','Wavenumber','Bandpass')):
                continue
            source_hashes.append((name,hashlib.sha256(data).hexdigest()))
            try:
                lines=data.decode('utf-8-sig').splitlines(); header=lines[0].strip()
                m=re.match(r'splib07a\s+Record=(\d+):\s+(.+?)\s+(NIC4\S*)\s+(RREF|AREF)\s*$',header)
                if not m:
                    raise ValueError('Expected a measured splib07a NIC4 RREF/AREF header.')
                values=np.loadtxt(io.StringIO('\n'.join(lines[1:])))
                if values.shape != (4595,):
                    raise ValueError(f'Expected 4595 NIC4 values; found shape {values.shape}.')
                values=np.where((values < -1e30) | ~np.isfinite(values),np.nan,values)
                label=m[2].split()[0]
                if m[2].startswith('Sodium Bicarbonate '): label='Sodium Bicarbonate'
                mineral=aliases.get(label,label)
                self.records.append({'usgs_index':len(self.records),'reference_id':m[1],
                    'mineral':mineral,'original_label':label,'description':m[2],
                    'measurement_type':m[4],'instrument_code':m[3], 'purity_codes':m[3][4:], 'filename':name,
                    'header':header,'values':values,'broad_label':label in BROAD_LABELS})
            except (ValueError,UnicodeError) as exc:
                skipped.append({'filename':name,'reason':str(exc)})
        if not self.records:
            raise ValueError('No usable splib07a NIC4 reflectance references found.')
        self.table=pd.DataFrame([{k:v for k,v in r.items() if k!='values'} for r in self.records])
        self.skipped=pd.DataFrame(skipped)
        self.fingerprint=digest_object({'files':source_hashes,'aliases':aliases,
            'axes':{k:v['sha256'] for k,v in _EMBEDDED_AXES.items()}})



@dataclass(frozen=True)
class SectionSource:
    archive: Path
    prefix: str
    @property
    def name(self): return PurePosixPath(self.prefix).name
    def __str__(self): return str(self.archive)+'::'+self.prefix


def _is_spectrum(name):
    p=PurePosixPath(name.replace('\\','/'))
    if p.is_absolute() or '..' in p.parts: raise ValueError('Unsafe spectrum member path.')
    return (p.suffix.lower() in ('.spa','.csv') and
            not any(t.startswith('.') or t=='__MACOSX' for t in p.parts) and
            not re.search(BACKGROUND_PATTERN,p.stem,re.I))


class SampleCatalog:
    """Index each archive once; keep one shared reader per ZIP for streaming.

    A single SPA or CSV selects only that file, even when other maps are nearby.
    Auto chooses ZIP sources if present, avoiding extracted-copy double counting.
    Use source_mode='folders' for extracted sections. CSV support is two numeric
    columns per spectrum (wavenumber cm-1, stored signal), not a wide map matrix.
    """
    def __init__(self, path, source_mode='auto'):
        self.path=Path(path).expanduser().resolve();self.sections=[];self._archives={}
        if source_mode not in ('auto','zip','folders'): raise ValueError('Use auto, zip or folders.')
        if not self.path.exists(): raise FileNotFoundError(self.path)
        if self.path.is_file():
            if self.path.suffix.lower() in ('.spa', '.csv'):
                if source_mode == 'zip':
                    raise ValueError('Use auto or folders for an individual spectrum.')
                stat = self.path.stat()
                items = [(self.path.name, stat.st_size, stat.st_mtime_ns)]
                self.sections.append(Section(self.path.parent, items, selector=self.path.name))
                return
            if self.path.suffix.lower() != '.zip':
                raise ValueError('Select a single SPA or CSV, a sample folder, or a ZIP.')
            if source_mode == 'folders':
                raise ValueError('Select auto or zip when SAMPLE_FOLDER points to a ZIP.')
            archives=[self.path]; directories=[]
        else:
            archives=sorted((p for p in self.path.rglob('*.zip') if not any(
                t.startswith('.') or t=='__MACOSX' for t in p.relative_to(self.path).parts)),key=natural_key)
            directories=[]
            if source_mode=='folders' or (source_mode=='auto' and not archives):
                for root,dirs,files in os.walk(self.path):
                    dirs[:]=[d for d in dirs if not d.startswith('.') and d!='__MACOSX']
                    names=[n for n in files if _is_spectrum(n)]
                    if names: directories.append((Path(root),sorted(names,key=natural_key)))
        if source_mode=='zip' or (source_mode=='auto' and archives):
            for archive in archives:
                z=zipfile.ZipFile(archive);self._archives[str(archive)]=z; groups=defaultdict(list);seen=set()
                for info in progress(z.infolist(), desc='Indexing ' + archive.name, unit='file'):
                    if info.is_dir() or not _is_spectrum(info.filename): continue
                    if info.filename in seen: raise ValueError('Duplicate spectrum names in archive.')
                    seen.add(info.filename)
                    if info.file_size>8*1024**2: raise ValueError('Unexpectedly large individual spectrum.')
                    groups[str(PurePosixPath(info.filename).parent)].append((info.filename,info.file_size,info.CRC))
                for prefix,items in sorted(groups.items(),key=lambda kv:natural_key(kv[0])):
                    base=self.path.parent if self.path.is_file() else self.path
                    label=archive.relative_to(base).as_posix()+'::'+prefix
                    self.sections.append(Section(SectionSource(archive,prefix),items,z,label))
        else:
            for directory,names in sorted(directories,key=lambda r:natural_key(r[0])):
                items = []
                for name in progress(names, desc='Indexing ' + directory.name, unit='file'):
                    stat = (directory / name).stat()
                    items.append((name, stat.st_size, stat.st_mtime_ns))
                self.sections.append(Section(directory,items,None,directory.relative_to(self.path).as_posix()))
        if not self.sections:
            raise ValueError('No SPA or individual two-column CSV sections found.')
    def close(self):
        for z in self._archives.values(): z.close()
    def __enter__(self): return self
    def __exit__(self,*args): self.close()
    def select(self, selection=0):
        if isinstance(selection,(int,np.integer)):
            if not 0<=selection<len(self.sections): raise IndexError('Section index outside inventory.')
            return self.sections[int(selection)]
        found=[s for s in self.sections if selection in (s.selector,s.name)]
        if len(found)!=1: raise ValueError('Select a unique section name or exact inventory selector.')
        return found[0]
    def inventory(self):
        return pd.DataFrame([{'section_index':i,'section':s.name,'selector':s.selector,
            'spectra':len(s),'last_valid_index':len(s)-1} for i,s in enumerate(self.sections)])


class Section:
    def __init__(self,source,items,archive=None,selector=None):
        self.source=source;self.archive=archive
        self.path=source.archive if isinstance(source,SectionSource) else Path(source)
        self.name=(source.archive.stem if isinstance(source,SectionSource) and source.prefix in ('', '.') else source.name)
        self.selector=selector or self.name
        items=sorted(items,key=lambda row:natural_key(row[0]));self.names=[x[0] for x in items]
        self.fingerprint=digest_object({'source':str(source),'items':items})
    def __len__(self): return len(self.names)
    def raw_bytes(self,index):
        if not 0<=index<len(self): raise IndexError(f'FTIR_INDEX must be 0–{len(self)-1}.')
        return self.archive.read(self.names[index]) if self.archive else (self.path/self.names[index]).read_bytes()
    def read(self,index,reader='fast'):
        data=self.raw_bytes(index)
        if self.names[index].lower().endswith('.spa'): return read_spa_bytes(data, reader)
        rows=read_text_spectrum(data)
        return rows,{'x_unit':'cm^-1','y_unit_code':None,'y_label':'Stored signal (CSV units)'}


def plot_spectrum(section,index=0,reader='fast'):
    data,meta=section.read(index,reader); valid=np.isfinite(data[:,0]) & (data[:,0]>0)
    wavenumber=data[valid,0]; order=np.argsort(wavenumber)
    fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
    ax.plot(wavenumber[order],data[valid,1][order],lw=1)
    ax.set(xlabel='Wavenumber (cm⁻¹)',xlim=(4000,700),ylabel=meta['y_label'],
           title=f'{section.name} · spectrum {index} · original stored signal')
    ax.grid(alpha=.2)
    return fig,meta


def _runs(valid,x):
    idx=np.flatnonzero(valid)
    if not len(idx): return []
    split=np.flatnonzero((np.diff(idx)>1) | (np.diff(x[idx])>1.5*np.median(np.diff(x))))+1
    return np.split(idx,split)


def resample_without_gaps(x,y,grid,max_gap):
    x,y=np.asarray(x,float),np.asarray(y,float)
    good=np.isfinite(x)&(x>0);x,y=x[good],y[good];order=np.argsort(x);x,y=x[order],y[order]
    if len(x)<5 or np.any(np.diff(x)<=0): raise ValueError('Need unique, increasing spectral coordinates.')
    # Retain explicit invalid channels. Neither missing endpoints nor long gaps extrapolate.
    finite=np.isfinite(y); idx=np.flatnonzero(finite); out=np.full(len(grid),np.nan)
    if not len(idx): return out
    split=np.flatnonzero((np.diff(idx)>1)|(np.diff(x[idx])>max_gap))+1
    for run in np.split(idx,split):
        if len(run)<2: continue
        m=(grid>=x[run[0]])&(grid<=x[run[-1]])
        out[m]=np.interp(grid[m],x[run],y[run])
    return out


def process_curve(grid,raw,config):
    valid=np.isfinite(raw)
    if valid.sum()<10 or np.ptp(raw[valid])<=1e-12:
        raise ValueError('Featureless or insufficient raw spectrum.')
    clean=raw.copy();smooth=raw.copy();baseline=np.full_like(raw,np.nan)
    spikes=np.zeros(len(raw),bool)
    for run in _runs(valid,grid):
        if len(run)<5:
            valid[run]=False;continue
        xx,yy=grid[run],raw[run].copy()
        flagged=isolated_spikes(yy,config.spike_sigma) if config.spike_action!='off' else np.zeros(len(run),bool)
        spikes[run]=flagged
        if config.spike_action=='repair' and flagged.any():
            yy[flagged]=np.interp(xx[flagged],xx[~flagged],yy[~flagged])
        clean[run]=yy;smooth[run]=smooth_curve(xx,yy,config)
        baseline[run]=baseline_curve(xx,smooth[run],config)
    corrected=smooth-baseline;corrected[~valid]=np.nan
    if valid.sum()<10: raise ValueError('Insufficient continuous valid spectral data.')
    span=float(np.ptp(corrected[valid]));rawspan=float(np.ptp(raw[valid]))
    if span<=1e-12: raise ValueError('Featureless spectrum after preprocessing.')
    normalized=(corrected-np.nanmin(corrected))/span
    noise_parts=[np.diff(clean[r],n=2) for r in _runs(valid,grid) if len(r)>=5]
    curv=np.concatenate(noise_parts);noise=1.4826*np.median(abs(curv-np.median(curv)))/np.sqrt(6)
    snr=span/max(float(noise),1e-12)
    derivative=np.full_like(normalized,np.nan)
    for run in _runs(valid,grid):
        if len(run)>2: derivative[run]=np.gradient(normalized[run],grid[run])
    return {'raw':raw,'smooth':smooth,'baseline':baseline,'corrected':corrected,'normalized':normalized,
        'derivative':derivative,'valid':valid,'span':span,'raw_span':rawspan,'snr':float(snr),
        'spike_fraction':float(spikes.sum()/valid.sum()),'coverage':float(valid.mean())}


def read_spa_bytes(data,reader='fast'):
    if reader=='fast': return spa_from_bytes(data)
    if reader!='spectrochempy': raise ValueError('Unknown SPA reader.')
    import spectrochempy as scp
    dataset=scp.read_spa({'spectrum.spa':data},merge=False)
    if dataset is None or not hasattr(dataset,'x'):
        raise ValueError('SpectroChemPy did not return one spectral dataset.')
    unit=str(dataset.x.units).lower().replace(' ','').replace('⁻¹','^-1')
    if unit not in ('1/centimeter','1/cm','cm^-1','cm**-1'):
        raise ValueError(f'Expected cm^-1 spectral coordinates, found {dataset.x.units}. Interferograms are not spectra.')
    x=np.asarray(dataset.x.data,float).squeeze()
    y=np.asarray(np.ma.filled(np.ma.array(dataset.data,mask=dataset.mask),np.nan),float).squeeze()
    if x.ndim!=1 or y.ndim!=1 or len(x)!=len(y):
        raise ValueError('Expected exactly one SPA spectrum.')
    # Do not guess a percent/reflection convention for an unsupported Y unit.
    title=str(getattr(dataset,'title',''))
    units=str(dataset.units)
    if 'absorbance' in title.lower(): code=17
    elif 'transmittance' in title.lower() and ('percent' in units.lower() or '%' in units): code=16
    elif 'reflectance' in title.lower(): code=11 if ('percent' in units.lower() or '%' in units) else 21
    else: raise ValueError(f'Unrecognized stored signal convention: {title} [{units}]. Verify in OMNIC.')
    return np.column_stack((x,y)),{'x_unit':'cm^-1','y_unit_code':code,
        'y_label':Y_UNITS[code],'reader':'spectrochempy','stored_units':units,'title':title}


def write_table(frame,path,engine='auto'):
    """Optional Polars CSV writing; pandas fallback does not change the numbers."""
    if engine not in ('auto','pandas','polars'): raise ValueError('Use auto, pandas or polars.')
    if engine!='pandas':
        try:
            import polars as pl
        except ImportError:
            if engine=='polars': raise ImportError('Install polars or select TABULAR_ENGINE="pandas".')
        else:
            pl.DataFrame(frame.to_dict(orient='list')).write_csv(path)
            return Path(path)
    frame.to_csv(path,index=False)
    return Path(path)


def fit_parametric_curve(x,y,model,p0,bounds=(-np.inf,np.inf)):
    """Optional user-defined band fit for inspection; never used as modal weights."""
    from scipy.optimize import curve_fit
    x,y=np.asarray(x,float),np.asarray(y,float);valid=np.isfinite(x)&np.isfinite(y)
    if valid.sum()<=len(p0): raise ValueError('Insufficient valid points for the requested model.')
    parameters,covariance=curve_fit(model,x[valid],y[valid],p0=p0,bounds=bounds,maxfev=20000)
    fitted=np.full_like(y,np.nan);fitted[valid]=model(x[valid],*parameters)
    return {'parameters':parameters,'covariance':covariance,'fitted':fitted,
            'residual':y-fitted,'rmse':float(np.sqrt(np.mean((y[valid]-fitted[valid])**2))),
            'interpretation':'Diagnostic parametric band fit; not a mineral abundance estimate.'}


class GraphicalProgress(tqdm):
    """tqdm counters/timing rendered as a live HTML loading bar in Jupyter.

    CSS stripes animate while computation runs; width advances only after a
    committed batch. display_id updates the same output; no JavaScript needed.
    """
    def __init__(self, *args, **kwargs):
        self._handle = None
        self._finished = False
        self._interrupted = False
        self._last_html = ''
        kwargs.update(file=io.StringIO(), leave=True)
        super().__init__(*args, **kwargs)

    def html(self):
        import html
        total = self.total or 0
        percent = min(100., 100*self.n/total) if total else 0.
        elapsed = max(0., time.time()-self.start_t) if hasattr(self, 'start_t') else 0.
        new = self.n-getattr(self, 'initial', 0)
        rate = new/elapsed if elapsed > 0 and new > 0 else 0.
        remaining = (total-self.n)/rate if rate > 0 else None
        timing = f"Elapsed {self.format_interval(elapsed)} · "
        timing += f"{rate:.1f} {self.unit}/s · Remaining {self.format_interval(remaining)}" if remaining is not None else 'Preparing / estimating time'
        complete = self.n >= total and total > 0
        if complete and new <= 0: timing = 'Cached results reused · no matching rerun'
        state = 'Complete' if complete else ('Interrupted — saved batches retained' if self._interrupted else 'Partial — saved batches retained' if self._finished else 'Processing')
        color = '#15976a' if complete else '#b7791f' if self._finished else '#2878cc'
        animation = 'none' if self._finished or complete else 'ftir_progress_stripes 1s linear infinite'
        return f'''<style>@keyframes ftir_progress_stripes {{from {{background-position:0 0}} to {{background-position:40px 0}}}}</style>
<div style="font-family:system-ui;padding:12px 16px;margin:8px 0;border:1px solid #ccd5df;border-radius:10px;max-width:900px">
<div style="display:flex;justify-content:space-between;gap:12px"><strong>{html.escape(str(self.desc))}</strong><span>{percent:.1f}%</span></div>
<div role="progressbar" aria-label="{html.escape(str(self.desc), quote=True)}" aria-valuemin="0" aria-valuemax="{total}" aria-valuenow="{self.n}" style="height:20px;background:#e8edf3;border-radius:10px;overflow:hidden;margin:9px 0">
<div style="height:100%;width:{percent:.3f}%;background-color:{color};background-image:linear-gradient(45deg,rgba(255,255,255,.2) 25%,transparent 25%,transparent 50%,rgba(255,255,255,.2) 50%,rgba(255,255,255,.2) 75%,transparent 75%);background-size:40px 40px;animation:{animation};transition:width .3s ease"></div></div>
<div>{self.n:,} / {total:,} {html.escape(str(self.unit))} · {state}</div><small>{html.escape(timing)}</small></div>'''

    def display(self, msg=None, pos=None):
        from IPython.display import HTML, display
        self._last_html = self.html()
        if self._handle is None:
            self._handle = display(HTML(self._last_html), display_id=True)
        else:
            self._handle.update(HTML(self._last_html))

    def close(self):
        if getattr(self, '_finished', True): return
        self._finished = True
        if not self.disable: self.display()
        super().close()

    def __exit__(self, exc_type, exc, tb):
        self._interrupted = exc_type is not None
        return super().__exit__(exc_type, exc, tb)

_terminal_tqdm = tqdm
def progress(*args, **kwargs):
    try:
        from IPython import get_ipython
        if getattr(get_ipython(), 'kernel', None) is not None:
            return GraphicalProgress(*args, **kwargs)
    except ImportError:
        pass
    return _terminal_tqdm(*args, **kwargs)


def show_scrollable(table, height=350):
    from IPython.display import display, HTML
    display(HTML('<div style="max-height:'+str(int(height))+'px;overflow:auto;border:1px solid #ddd">'+table.to_html(index=False,escape=True)+'</div>'))


def prepare_unknown(data, metadata, grid, config):
    code = (metadata or {}).get('y_unit_code')
    if code not in (None, 11, 16, 21):
        raise ValueError(f'Stored signal code {code} is incompatible with reflection measurements.')
    data = np.asarray(data, dtype=float)
    if data.ndim != 2 or data.shape[1] != 2:
        raise ValueError('A spectrum must contain wavenumber and signal columns.')
    signal = data[:, 1]
    if config.input_representation == 'reflection_percent':
        signal = signal / 100.0
    # OMNIC percent signals acquired in reflection are treated as relative reflection.
    raw = resample_without_gaps(data[:, 0], signal, grid, config.max_gap_cm)
    if np.isfinite(raw).mean() < config.min_input_coverage:
        raise ValueError('Collected spectrum covers too little of the selected comparison interval.')
    return process_curve(grid, raw, config)

def input_signature(path,source_mode='auto'):
    """Detect ordinary source edits before reusing in-memory notebook inputs.

    Contents are hashed by USGSLibrary; source spectra use ZIP CRCs or file
    size/mtime in Section fingerprints. Explicit refresh handles timestamp-
    preserving external restores. Do not point this at a results directory.
    """
    path=Path(path).expanduser().resolve()
    if path.is_file():
        stat=path.stat();return digest_object((str(path),stat.st_size,stat.st_mtime_ns))
    if not path.is_dir(): raise FileNotFoundError(path)
    files=[]
    for root,dirs,names in os.walk(path):
        dirs[:]=[d for d in dirs if not d.startswith('.') and d!='__MACOSX']
        for name in names:
            p=Path(root)/name
            if not name.startswith('.') and p.suffix.lower() in ('.zip','.spa','.csv','.txt','.dpt'):
                stat=p.stat();files.append((str(p.relative_to(path)),stat.st_size,stat.st_mtime_ns))
    archives=[r for r in files if r[0].lower().endswith('.zip')]
    if source_mode=='zip' or (source_mode=='auto' and archives): files=archives
    return digest_object(sorted(files))

# Both reference collections retain the native signal and its measurement provenance.
@dataclass
class ReferenceCollection:
    source: str
    path: Path
    records: list
    table: pd.DataFrame
    skipped: pd.DataFrame
    fingerprint: str


# These allowlists describe records in the published releases. Maps and XRD results
# do not select references. Unreviewed material and multi-phase mixtures are logged.
SOURCES = ('USGS', 'IRIS', 'Mendeley', 'CSIRO', 'Synthetic')
IRIS_PHASES = {
    2:'Labradorite', 5:'Oligoclase', 6:'Oligoclase', 13:'Quartz', 22:'Diopside',
    28:'Labradorite', 53:'Enstatite', 73:'Sanidine', 84:'Oligoclase', 125:'Albite',
    134:'Diopside', 151:'Microcline', 152:'Microcline', 163:'Albite', 164:'Albite',
    165:'Albite', 166:'Albite', 167:'Albite', 168:'Andesine', 187:'Olivine',
    190:'Labradorite', 249:'Olivine', 265:'Bytownite', 330:'Antigorite',
    370:'Calcite', 539:'Calcite', 649:'Enstatite', 650:'Clinoenstatite',
    710:'Pyrite', 716:'Siderite', 719:'Rhodochrosite',
}
IRIS_NAMES = {
    53:('Enstatite','Enstatit','En100'), 151:('Prilep Microcline',),
    152:('Microcline Or100',), 187:('San Carlos Olivine',),
    330:('Serpentine - Antigorite',), 649:('Orthoenstatite',)
}
# Exact author labels. Varieties with an established parent share a reporting label.
# Ambiguous trade names, composite gemstones and generic plagioclase are held for review.
_MENDELEY_SINGLE = """
Almandine Analcime Aragonite Atacamite Beryl Brushite Cerussite Chabazite
Corundum Danburite Diopside Epidote Gypsum Halite Harmotome Hedenbergite Hematite
Ilvaite Jadeite Kaolinite Labradorite Lepidolite Malachite Mesolite Muscovite
Natrolite Orthoclase Pargasite Rhodochrosite Rhodonite Schorl Siderite Smithsonite
Sodalite Staurolite Strontianite Topaz Vesuvianite Whewellite Zoisite
"""
MENDELEY_PHASES = {name.casefold(): name for name in _MENDELEY_SINGLE.split()}
for _phase, _labels in {
    'Calcite': ('Calcite_Rhombohedral','Calcite_Scalenohedral'),
    'Quartz': ('Quartz Pink','Amethyst','Citrine','Smoky Quartz','Vermarine'),
    'Corundum': ('Ruby','Sapphire dark blue','Sapphire light blue'),
    'Beryl': ('Aquamarine','Emerald'), 'Spodumene': ('Hiddenite','Kunzite'),
    'Grossular': ('Hessonite',), 'Muscovite': ('Fuchsite',),
    'Olivine': ('Peridot',), 'Zircon': ('Zircon gray','Zircon reddish brown'),
    'Dravite': ('Dravite brown parallel c axis','Dravite green paralle c axis'),
    'Rossmanite': ('Rossmanite parallel c axis',), 'Tsilaisite': ('Tsilaisite parallel c axis',),
    'Elbaite': ('Elbaite pink parallel c axis',),
    'Uvite': ('Uvite black stubby','Uvite brown parallel c axis'),
    'Diamond': ('Diamond Ia','Diamond IaA','Diamond IaB'),
}.items():
    MENDELEY_PHASES.update({name.casefold(): _phase for name in _labels})


def _members(path, suffix, description):
    def eligible(name):
        return (name.lower().endswith(suffix) and
                all(not (p.startswith('.') or p == '__MACOSX') for p in PurePosixPath(name).parts))
    if path.is_file() and path.suffix.lower() == '.zip':
        with zipfile.ZipFile(path) as archive:
            names = sorted((n for n in archive.namelist() if eligible(n)), key=natural_key)
            if len(names) != len(set(names)):
                raise ValueError(f'Duplicate member names in {path}.')
            for name in progress(names, desc=description, unit='ref', disable=not names):
                yield name, archive.read(name)
    elif path.is_dir():
        names = sorted((file.relative_to(path).as_posix() for file in path.rglob('*')
                        if file.is_file() and eligible(file.relative_to(path).as_posix())),
                       key=natural_key)
        for name in progress(names, desc=description, unit='ref', disable=not names):
            yield name, (path / name).read_bytes()
    else:
        raise FileNotFoundError(f'Select a reference ZIP or its extracted directory: {path}')


def _iris_curve(name, data):
    text = data.decode('utf-8-sig', errors='replace')
    header, marker, numeric = text.partition('#Reflectance')
    lines = header.splitlines()
    if not marker or len(lines) < 4 or not re.fullmatch(r'#Wavenumber\s+#Wavelength', lines[-1].strip(), re.I):
        raise ValueError('Expected IRIS wavenumber, wavelength and reflectance columns.')
    try:
        sample_id = int(lines[1].strip())
    except ValueError as exc:
        raise ValueError('Unknown IRIS sample ID.') from exc
    original = lines[2].strip()
    mineral = IRIS_PHASES.get(sample_id)
    if mineral is None or original not in IRIS_NAMES.get(sample_id, (mineral,)):
        raise ValueError('Outside reviewed single-mineral ID and specimen-label list.')
    if not re.match(rf'{sample_id}_', PurePosixPath(name).name):
        raise ValueError('IRIS ID disagrees with the filename.')
    params = {}
    for line in lines:
        if 'Background Parameters' in line:
            break
        fields = [s.strip() for s in line.split('\t')]
        if len(fields) >= 2:
            params[fields[0]] = fields[1]
    if not 10 <= float(params['Temperature']) <= 35:
        raise ValueError('Outside the ambient-temperature reference selection (10–35 °C).')
    points = np.loadtxt(io.StringIO(numeric), ndmin=2)
    if points.shape[1] != 3 or not np.allclose(points[:, 0]*points[:, 1], 10000, rtol=.002):
        raise ValueError('IRIS coordinate columns disagree.')
    geometry = (f"{params.get('Unit','')} · {params.get('Grainsize','?')} µm · "
                f"i={params.get('Incident Angle','?')}°, e={params.get('Emergent Angle','?')}°")
    return mineral, points[:, 0], points[:, 2], dict(
        reference_id=f"IRIS {sample_id} / {PurePosixPath(name).stem}", original_label=original,
        measurement_geometry=geometry, measurement_type='IRIS MIR reflectance',
        native_y_label='Reflectance (IRIS native scale)', resolution_cm=float(params['Resolution']),
        source_dois=' | '.join(dict.fromkeys(re.findall(r'10\.\d{4,9}/[^\s;]+', header, re.I))),
        unit_evidence='IRIS measurement-data header', temperature_C=float(params['Temperature']),
        sample_id=sample_id, pressure_Pa=params.get('Pressure'), acquisition_unit=params.get('Unit'))


def _opus_reflectance(data):
    """Read the result-reflectance block in the Izzo v1 OPUS files, including its scale."""
    if len(data) < 24:
        raise ValueError('Truncated OPUS header.')
    offset, capacity, count = struct.unpack_from('<III', data, 12)
    if not 0 < count <= capacity or offset < 24 or offset + 12*count > len(data):
        raise ValueError('Invalid OPUS directory.')
    blocks = {}
    for kind, words, start in struct.iter_unpack('<III', data[offset:offset+12*count]):
        if kind in (0x301f, 0x300f):
            if kind in blocks or not start or start + 4*words > len(data):
                raise ValueError('Ambiguous or truncated result reflectance block.')
            blocks[kind] = data[start:start+4*words]
    if len(blocks) != 2:
        raise ValueError('OPUS result is outside the external-reflectance channel.')
    status = blocks[0x301f]
    fields = {}
    pos = 0
    while pos + 8 <= len(status):
        key = status[pos:pos+3]
        if key == b'END':
            break
        fmt, words = struct.unpack_from('<HH', status, pos+4)
        end = pos+8+2*words
        if end > len(status):
            raise ValueError('Truncated OPUS parameter.')
        value = status[pos+8:end]
        if fmt == 0 and len(value) >= 4:
            fields[key] = struct.unpack_from('<i',value)[0]
        elif fmt == 1 and len(value) >= 8:
            fields[key] = struct.unpack_from('<d',value)[0]
        else:
            fields[key] = value.rstrip(b'\0')
        pos = end
    n = fields[b'NPT']
    if (fields[b'DXU'] != b'WN' or fields[b'DPF'] != 1 or
            not 10 <= n <= len(blocks[0x300f])//4):
        raise ValueError('Unexpected OPUS coordinate, numeric format or point count.')
    y = np.frombuffer(blocks[0x300f], dtype='<f4', count=n).astype(float)*fields[b'CSF']
    if not np.allclose([y.min(),y.max()], [fields[b'MNY'], fields[b'MXY']], rtol=1e-5, atol=2e-6):
        raise ValueError('Decoded ordinates disagree with the OPUS stored extrema.')
    return np.linspace(fields[b'FXV'], fields[b'LXV'], n), y


MENDELEY_CSV_COLUMNS = ('wavenumber_cm-1', 'native_reflection_signal')


def _mendeley_members(path):
    """Prefer an original DPT when the same record also has a converted CSV."""
    native_ids, csv_ids = set(), set()
    for name, data in _members(path, '.dpt', 'Reading Mendeley DPT'):
        native_ids.add(PurePosixPath(name).name.casefold())
        yield name, data
    for name, data in _members(path, '.dpt.csv', 'Reading Mendeley CSV'):
        record_id = PurePosixPath(name).stem.casefold()
        if record_id in native_ids:
            continue
        if record_id in csv_ids:
            raise ValueError(f'Duplicate converted Mendeley reference: {record_id}')
        csv_ids.add(record_id)
        yield name, data


def _mendeley_curve(name, data):
    member = PurePosixPath(name)
    converted = member.suffix.lower() == '.csv'
    reference_id = member.stem if converted else member.name
    label = re.sub(r'(?:\.\d+)?\.*$', '', PurePosixPath(reference_id).stem).strip()
    mineral = MENDELEY_PHASES.get(label.casefold())
    if mineral is None:
        raise ValueError('Outside reviewed mineral list (rocks, mixtures, organics or unresolved labels).')
    if converted:
        stream = io.BytesIO(data)
        header = stream.readline().decode('utf-8-sig').strip()
        if tuple(header.split(',')) != MENDELEY_CSV_COLUMNS:
            raise ValueError('Expected Mendeley CSV columns ' + ','.join(MENDELEY_CSV_COLUMNS))
        points = np.loadtxt(stream, delimiter=',', ndmin=2)
        if points.shape[1] != 2:
            raise ValueError('Expected two numeric columns in the converted Mendeley CSV.')
        x, y = points.T
        evidence = 'Native external-reflection signal transcribed from the reviewed Mendeley DPT'
    elif data.startswith(bytes.fromhex('0a0afefe')):
        x, y = _opus_reflectance(data)
        evidence = 'Bruker OPUS result reflectance block'
    elif label in ('Brushite','Uvite black stubby'):
        points = np.loadtxt(io.BytesIO(data), delimiter=',', ndmin=2)
        if points.shape[1] != 2:
            raise ValueError('Expected the two published DPT columns.')
        x, y = points.T
        evidence = 'Author-paired figure labels the text-table ordinate Reflectance (a.u.)'
    else:
        raise ValueError('Text export lacks a reviewed ordinate designation.')
    return mineral, x, y, dict(reference_id=reference_id, original_label=label,
        measurement_geometry='Bruker ALPHA-R, contactless external reflection',
        measurement_type='External reflectance (author scale)', native_y_label='Reflectance (author units)',
        resolution_cm=4., unit_evidence=evidence)


@contextlib.contextmanager
def _csiro_package(path):
    """Read from the distributed CSV package, or its extracted directory."""
    if path.is_dir():
        root = path if (path / 'index.csv').is_file() else path / 'CSIRO_MIR_Reference_Library'
        root = root.resolve()

        def read_file(relative):
            target = (root / relative).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f'CSIRO index points outside the package: {relative}')
            return target.read_bytes()

        yield read_file
    elif path.is_file() and zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            indexes = [PurePosixPath(s) for s in names
                       if PurePosixPath(s).name == 'index.csv' and '__MACOSX' not in PurePosixPath(s).parts]
            if len(indexes) != 1:
                raise ValueError('Select the CSIRO CSV reference package containing a single index.csv.')
            if len(set(names)) != len(names):
                raise ValueError('Duplicate member names in CSIRO reference package.')
            prefix = indexes[0].parent
            yield lambda relative: archive.read((prefix / relative).as_posix())
    else:
        raise FileNotFoundError(f'CSIRO reference package unavailable: {path}')


def _csiro_records(path, source="CSIRO"):
    """Load native CSIRO spectra and preserve the published sample descriptions."""
    records, skipped = [], []
    with _csiro_package(path) as read_file:
        index_bytes = read_file('index.csv')
        index = pd.read_csv(io.BytesIO(index_bytes), dtype=str, keep_default_na=False)
        required = {'csv_path', 'spectrum_id', 'mineral', 'source_label', 'reference_use'}
        if missing := required - set(index.columns):
            raise ValueError(f'CSIRO index is missing columns: {sorted(missing)}')
        synthetic = source == "Synthetic"
        simulated = index.get("data_origin", pd.Series("", index=index.index)).eq("synthetic")
        if (synthetic and not simulated.all()) or (not synthetic and simulated.any()):
            raise ValueError("Use Synthetic for generated examples and CSIRO for measured reference packages.")
        if index.csv_path.duplicated().any() or index.spectrum_id.duplicated().any():
            raise ValueError('Duplicate CSIRO spectrum ID or CSV path in index.')
        hashes = [('index.csv', hashlib.sha256(index_bytes).hexdigest())]
        for row in progress(index.itertuples(index=False), total=len(index), desc=f'Reading {source}', unit='ref'):
            name = row.csv_path
            relative = PurePosixPath(name)
            if (not relative.parts or relative.is_absolute() or '..' in relative.parts
                    or relative.suffix.lower() != '.csv' or '\\' in name):
                raise ValueError(f'Invalid CSIRO CSV path in index: {name!r}')
            if row.reference_use not in ('single_mineral', 'group'):
                skipped.append({'filename': name, 'spectrum_id': row.spectrum_id, 'source_label': row.source_label,
                                'reference_use': row.reference_use, 'reason': getattr(row, 'reference_use_reason', 'Catalogued for review only')})
                continue
            try:
                data = read_file(relative)
                hashes.append((name, hashlib.sha256(data).hexdigest()))
                frame = pd.read_csv(io.BytesIO(data), usecols=['wavelength_nm', 'wavenumber_cm-1', 'reflectance'])
                wavelength = frame['wavelength_nm'].to_numpy(dtype=float)
                wavenumber = frame['wavenumber_cm-1'].to_numpy(dtype=float)
                y = frame['reflectance'].to_numpy(dtype=float)
                if (len(y) < 10 or not np.isfinite(wavelength).all() or not np.isfinite(wavenumber).all()
                        or np.any(wavelength <= 0) or not np.allclose(wavenumber, 1e7 / wavelength, rtol=1e-5)
                        or not (np.all(np.diff(wavelength) > 0) or np.all(np.diff(wavelength) < 0))
                        or np.isfinite(y).sum() < 10 or np.isinf(y).any()):
                    raise ValueError('Invalid wavelength, wavenumber or reflectance data.')
                if not row.spectrum_id.strip() or not row.mineral.strip():
                    raise ValueError('Empty spectrum ID or mineral name.')
                display_name = row.mineral.strip()
                if row.reference_use == 'group' and not re.search(r'\bgroup\b', display_name, re.I):
                    display_name += ' (group/series)'
                native_resolution = getattr(row, 'resolution_cm', '')
                resolution = float(native_resolution) if native_resolution.strip() else np.nan
                records.append(dict(
                    reference_index=len(records), source=source, reference_id=row.spectrum_id,
                    mineral=display_name, original_label=row.source_label, filename=name,
                    reference_use=row.reference_use, resolution_cm=resolution,
                    sample_id=getattr(row, 'sample_id', ''), reported_purity=getattr(row, 'purity', ''),
                    reported_impurities=getattr(row, 'impurities', ''),
                    reference_use_reason=getattr(row, 'reference_use_reason', ''),
                    measurement_type='Synthetic reflectance' if synthetic else 'CSIRO MIR reflectance',
                    measurement_geometry='Mathematical simulation' if synthetic else 'Bruker A 562-G integrating sphere, gold reference',
                    native_x=wavelength, native_y=y, native_x_label='Wavelength (nm)',
                    native_y_label='Absolute reflectance (fraction)', wavenumber=wavenumber,
                    comparison_values=y, comparison_kind='reflectance', reflectance_eligible=True,
                    unit_evidence='Generated by generate_demo.py' if synthetic else 'CSIRO MIR SRL 1.0 · doi:10.25919/e11n-q040'))
            except (FileNotFoundError, KeyError, ValueError) as exc:
                skipped.append({'filename': name, 'spectrum_id': row.spectrum_id, 'source_label': row.source_label,
                                'reference_use': row.reference_use, 'reason': str(exc)})
    return records, skipped, digest_object(hashes)


def load_reference_library(path, source):
    """Read any one of the supported reference archives or extracted folders; retain import decisions."""
    path = Path(path).expanduser().resolve()
    if source not in SOURCES:
        raise ValueError(f'Choose one of {SOURCES}.')
    records, skipped = [], []
    if source in ('CSIRO', 'Synthetic'):
        records, skipped, signature = _csiro_records(path, source)
    elif source == 'USGS':
        base = USGSLibrary(path)
        for r in base.records:
            records.append(dict(r, reference_index=len(records), source=source, comparison_kind='reflectance',
                native_x=nic4_axis('wavelength'), native_y=r['values'], native_x_label='Wavelength (µm)',
                native_y_label=f"Stored reflectance ({r['measurement_type']})", resolution_cm=4.,
                wavenumber=nic4_axis('wavenumber'), comparison_values=r['values'], reflectance_eligible=True,
                measurement_geometry='USGS Nicolet biconical reflectance', unit_evidence='USGS splib07a header'))
        skipped = base.skipped.to_dict('records')
        signature = base.fingerprint
    else:
        members, reader = ((_members(path, '.txt', 'Reading IRIS'), _iris_curve) if source == 'IRIS'
                           else (_mendeley_members(path), _mendeley_curve))
        hashes = []
        for name, data in members:
            hashes.append((name,hashlib.sha256(data).hexdigest()))
            try:
                mineral, x, y, meta = reader(name, data)
                if (len(x) < 10 or not np.isfinite(x).all() or not np.isfinite(y).all() or
                        not (np.all(np.diff(x)>0) or np.all(np.diff(x)<0)) or np.min(x) <= 0):
                    raise ValueError('Invalid coordinates or non-finite native signal.')
                records.append(dict(meta, reference_index=len(records), source=source, filename=name, mineral=mineral,
                    native_x=x, native_y=y, native_x_label='Wavenumber (cm⁻¹)', wavenumber=x,
                    comparison_values=y, comparison_kind='reflectance', reflectance_eligible=True))
            except (ValueError, KeyError, struct.error, IndexError) as exc:
                skipped.append(dict(filename=name, reason=str(exc)))
        signature = digest_object((hashes, [(r['filename'], r['mineral']) for r in records], skipped))
    if not records:
        raise ValueError(f'No reviewed {source} reflectance spectra at {path}. '
                         f'First exclusion: {skipped[:1]}')
    table = pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v, np.ndarray)} for r in records])
    exclusion_columns = (['filename','spectrum_id','source_label','reference_use','reason'] if source in ('CSIRO', 'Synthetic')
                         else ['filename','reason'])
    return ReferenceCollection(source, path, records, table, pd.DataFrame(skipped,columns=exclusion_columns), signature)


def export_reference_inventory(library, root, *, export_curves=False):
    folder = Path(root) / 'references' / library.source / library.fingerprint[:12]
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in (('reviewed',library.table),('excluded',library.skipped)):
        with _bulk_atomic(folder / (name+'.csv')) as path:
            table.to_csv(path,index=False)
    if export_curves:
        for r in progress(library.records, desc='Exporting reference CSVs', unit='ref'):
            filename = (r['reference_id'] + '.csv' if library.source == 'Mendeley' else
                        f"{r['reference_index']:04d}_{_result_label(r['mineral'])}.csv")
            target = folder / filename
            with _bulk_atomic(target) as path:
                pd.DataFrame({'wavenumber_cm-1':r['wavenumber'], 'native_reflection_signal':r['native_y']}).to_csv(path,index=False)
    return folder



def _selected_reference(library, index):
    if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)) or not 0 <= index < len(library.records):
        raise IndexError(f'{library.source} index must be from 0 through {len(library.records) - 1}.')
    return library.records[index]


def plot_original_reference(library, index=0):
    """Plot values as stored with the database's native horizontal coordinate."""
    r = _selected_reference(library, index)
    fig, ax = plt.subplots(figsize=(10, 4), layout='constrained')
    ax.plot(r['native_x'], r['native_y'], lw=1.2)
    valid = np.isfinite(r['native_y'])
    ax.set(xlim=(float(r['native_x'][valid][0]), float(r['native_x'][valid][-1])),
           xlabel=r['native_x_label'], ylabel=r['native_y_label'],
           title=f"{r['source']} {index} · {r['mineral']} · {r['reference_id']}")
    ax.grid(alpha=.2)
    return fig, ax


def plot_reference_comparison_axes(library, index=0):
    """Plot measured reflectance ratios or a labeled relative-intensity view on common axes.

    USGS, IRIS and CSIRO supply reflectance values. Mendeley uses author units,
    so only that preview is min–max normalized within the displayed window.
    """
    r = _selected_reference(library, index)
    x = np.asarray(r['wavenumber'], dtype=float)
    y = np.asarray(r['comparison_values'], dtype=float)
    window = (x >= 400) & (x <= 4000)
    x, y = x[window], y[window]
    finite = np.isfinite(y)
    fig, ax = plt.subplots(figsize=(10, 4), layout='constrained')
    is_relative_intensity = library.source == 'Mendeley'
    ylabel = ('Relative external-reflection intensity (normalized 0–1)' if is_relative_intensity
              else 'Reflectance ratio (fraction)')
    if not finite.any():
        ax.text(.5, .5, 'No measured channels in this window.',
                ha='center', va='center', transform=ax.transAxes)
    elif is_relative_intensity and np.ptp(y[finite]) == 0:
        ax.text(.5, .5, 'The signal is constant in this window and cannot be normalized.',
                ha='center', va='center', transform=ax.transAxes)
    else:
        signal = (y - y[finite].min()) / np.ptp(y[finite]) if is_relative_intensity else y
        # Explicit missing channels remain NaN. Break the line if the source
        # also omitted a block of coordinates entirely.
        # CSIRO exported its channels on a regular wavelength grid. Spacing varies
        # across the reciprocal axis even when every native channel is present.
        gap_axis = r['native_x'][window] if library.source in ('CSIRO', 'Synthetic') else x
        step = np.abs(np.diff(gap_axis))
        gaps = np.flatnonzero(step > 1.5 * np.median(step)) + 1 if step.size else []
        ax.plot(np.insert(x, gaps, np.nan), np.insert(signal, gaps, np.nan),
                lw=1.2, marker='.' if finite.sum() == 1 else None)
        outside = int(np.count_nonzero(finite & ((signal < 0) | (signal > 1))))
        if outside:
            ax.text(.01, .98, f'{outside:,} channels outside 0–1. See native plot for full values.',
                    transform=ax.transAxes, ha='left', va='top', fontsize=9,
                    bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .85})
    ax.set(xlim=(4000, 400), ylim=(0, 1), xticks=[4000, 3500, 3000, 2500, 2000, 1500, 1000, 400],
           xlabel='Wavenumber (cm⁻¹)', ylabel=ylabel,
           title=f"{library.source} · {r['mineral']} · {r['measurement_geometry']}")
    ax.grid(alpha=.2)
    return fig, ax


class _ReferenceMoments:
    """Reusable sums for correlations and RMSE over each pair's shared channels."""

    def __init__(self, references):
        finite = np.isfinite(references)
        self.complete = bool(finite.all())
        self.mask = None if self.complete else finite.astype(float)
        self.values = references if self.complete else np.where(finite, references, 0.0)
        self.squares = self.values ** 2
        self.sum = self.values.sum(axis=1)
        self.square_sum = self.squares.sum(axis=1)
        self.count = finite.sum(axis=1)

    def compare(self, curves, *, need_rmse):
        valid = np.isfinite(curves)
        whole = bool(valid.all())
        a = curves if whole else np.where(valid, curves, 0.0)
        if self.complete:
            n = valid.sum(axis=1)[:, None]
            a_sum = a.sum(axis=1)[:, None]
            aa_sum = (a ** 2).sum(axis=1)[:, None]
        else:
            n = self.count[None, :] if whole else valid.astype(float) @ self.mask.T
            a_sum = a @ self.mask.T
            aa_sum = (a ** 2) @ self.mask.T
        if whole:
            b_sum = self.sum[None, :]
            bb_sum = self.square_sum[None, :]
        else:
            mask = valid.astype(float)
            b_sum = mask @ self.values.T
            bb_sum = mask @ self.squares.T
        cross = a @ self.values.T
        count = np.maximum(n, 1)
        covariance = cross - (a_sum * b_sum) / count
        variance_product = np.maximum(aa_sum - (a_sum ** 2) / count, 0) * np.maximum(
            bb_sum - (b_sum ** 2) / count, 0)
        denom = np.sqrt(variance_product)
        corr = np.divide(covariance, denom, out=np.zeros_like(cross), where=denom > 1e-12)
        rmse = None
        if need_rmse:
            rmse = np.sqrt(np.maximum(aa_sum + bb_sum - 2 * cross, 0) / count)
        return corr, rmse, np.broadcast_to(n, cross.shape)


def comparison_grid(c):
    grid = np.arange(c.minimum, c.maximum + .01 * c.grid_step, c.grid_step)
    for low, high in c.excluded_regions:
        grid = grid[(grid < low) | (grid > high)]
    if len(grid) < 20:
        raise ValueError('The selected wavenumber interval has fewer than 20 grid points.')
    return grid


class ReflectanceMatcher:
    """Rank all eligible reflectance records together, allowing one winner per pixel."""

    def __init__(self, library, config=None):
        from types import SimpleNamespace

        self.config = config or MatchConfig()
        check_processing_dependencies(self.config)
        libraries = list(library) if isinstance(library, (list, tuple)) else [library]
        selected = [lib.source for lib in libraries]
        if not selected or len(selected) != len(set(selected)) or set(selected) - set(SOURCES):
            raise ValueError('Select one or more distinct sources from USGS, IRIS, Mendeley and CSIRO.')
        if 'Synthetic' in selected and len(selected) > 1:
            raise ValueError('Keep the synthetic example separate from measured references.')
        libraries.sort(key=lambda lib: SOURCES.index(lib.source))
        self.database = '+'.join(lib.source for lib in libraries)
        self.scope = 'reflectance'
        records = [rec for lib in libraries for rec in lib.records]
        # Keep a broad target under one label across libraries for rankings and
        # composition. Each original record keeps its own measurement provenance.
        groups = {rec['mineral'].removesuffix(' (group/series)').casefold(): rec['mineral']
                  for rec in records if rec.get('reference_use') == 'group'}
        records = [dict(rec, mineral=groups.get(rec['mineral'].casefold(), rec['mineral']))
                   for rec in records] if groups else records
        self.library = SimpleNamespace(records=records, fingerprint=digest_object([lib.fingerprint for lib in libraries]))
        c = self.config
        self.grid = comparison_grid(c)

        self.reference_indices = []
        curves, derivatives, inventory = [], [], []
        for position, rec in enumerate(progress(records, desc=f'Preparing {self.database} {self.scope} references',
                                                 unit='ref')):
            entry = {k: rec[k] for k in ('source', 'mineral', 'reference_id', 'filename', 'comparison_kind',
                                         'measurement_type', 'measurement_geometry', 'resolution_cm', 'reflectance_eligible', 'reference_index')}
            entry.update(reference_use=rec.get('reference_use', ''), eligible_for_matching=False, coverage_fraction=np.nan, rejection_reason='')
            inventory.append(entry)
            try:
                raw = self.reference_signal(rec)
                entry['coverage_fraction'] = float(np.mean(np.isfinite(raw)))
                processed = process_curve(self.grid, raw, c)
                entry['coverage_fraction'] = processed['coverage']
                if processed['coverage'] < c.min_reference_coverage:
                    raise ValueError('Reference covers too little of the selected wavenumber interval.')
            except ValueError as exc:
                entry['rejection_reason'] = str(exc)
                continue
            entry['eligible_for_matching'] = True
            self.reference_indices.append(position)
            curves.append(processed['normalized'])
            derivatives.append(processed['derivative'])
        self.reference_inventory = pd.DataFrame(inventory)
        self.R = np.asarray(curves, dtype=float).reshape(-1, len(self.grid))
        self.D = np.asarray(derivatives, dtype=float).reshape(-1, len(self.grid))
        self._reflectance_stats = _ReferenceMoments(self.R)
        self._derivative_stats = _ReferenceMoments(self.D)
        self.fingerprint = digest_object({
            'engine': 'four_source_reflectance_v1', 'module': MODULE_SHA256,
            'library': self.library.fingerprint, 'database': self.database, 'scope': self.scope,
            'config': asdict(c), 'dependencies': processing_versions(c.spa_reader),
        })

    def reference_signal(self, rec):
        raw = resample_without_gaps(rec['wavenumber'], rec['comparison_values'], self.grid,
                                    self.config.max_gap_cm)
        target = getattr(self.config, 'reference_target_resolution_cm', None)
        native = rec['resolution_cm']
        if target is not None and target > native:
            from scipy.ndimage import gaussian_filter1d
            sigma_cm = np.sqrt(target**2 - native**2) / np.sqrt(8*np.log(2))
            for run in _runs(np.isfinite(raw), self.grid):
                raw[run] = gaussian_filter1d(raw[run], sigma_cm / self.config.grid_step, mode='reflect')
        return raw

    def prepare_unknown(self, data, metadata=None):
        return prepare_unknown(data, metadata, self.grid, self.config)

    def score_batch(self, processed):
        """Return score, shape correlation, derivative correlation, RMSE, and overlap."""
        u = np.asarray([p['normalized'] for p in processed], dtype=float).reshape(-1, len(self.grid))
        d = np.asarray([p['derivative'] for p in processed], dtype=float).reshape(-1, len(self.grid))
        with threadpool_limits(limits=self.config.cpu_threads):
            corr, rmse, n = self._reflectance_stats.compare(u, need_rmse=True)
            deriv, _, _ = self._derivative_stats.compare(d, need_rmse=False)
        coverage = n / len(self.grid)
        scores = (.55 * np.clip(corr, 0, 1) + .20 * np.clip(deriv, 0, 1)
                  + .25 * np.clip(1 - rmse, 0, 1))
        scores[coverage < self.config.min_reference_coverage] = -np.inf
        return scores, corr, deriv, rmse, coverage

    def rank_spectrum(self, section, index, top_n=15):
        """Return the best reference per mineral, with source and unrounded score."""
        if not isinstance(top_n, (int, np.integer)) or top_n < 1:
            raise ValueError('top_n must be a positive integer.')
        data, metadata = section.read(index, self.config.spa_reader)
        processed = self.prepare_unknown(data, metadata)
        scores, corr, deriv, rmse, coverage = (a[0] for a in self.score_batch([processed]))
        rows, seen = [], set()
        for j in np.argsort(-scores, kind='stable'):
            if not np.isfinite(scores[j]):
                break
            rec = self.library.records[self.reference_indices[j]]
            mineral_key = rec['mineral'].strip().casefold()
            if mineral_key in seen:
                continue
            seen.add(mineral_key)
            passed = bool(scores[j] > MATCH_THRESHOLD)
            rows.append({
                'rank': len(rows)+1, 'mineral': rec['mineral'], 'database': rec['source'],
                'reference_id': rec['reference_id'], 'relative_match_percent': 100 * float(scores[j]),
                'passed_threshold': passed, 'accepted_for_modal': passed and not rows and self.scope == 'reflectance',
                'measurement_type': rec['measurement_type'], 'comparison_kind': rec['comparison_kind'],
                'reference_use': rec.get('reference_use', ''),
                'coverage_percent': 100 * float(coverage[j]), 'shape_correlation': float(corr[j]),
                'derivative_correlation': float(deriv[j]), 'normalized_rmse': float(rmse[j]),
                'measurement_geometry': rec['measurement_geometry'], 'resolution_cm': rec['resolution_cm'],
                'reference_index': rec['reference_index'], 'reference_row': int(j), 'filename': rec['filename'],
            })
            if len(rows) == top_n:
                break
        columns = ['rank', 'mineral', 'database', 'reference_id', 'relative_match_percent', 'passed_threshold',
                   'accepted_for_modal', 'reference_use', 'measurement_type', 'comparison_kind', 'coverage_percent',
                   'shape_correlation', 'derivative_correlation', 'normalized_rmse',
                   'measurement_geometry', 'resolution_cm', 'reference_index', 'reference_row', 'filename']
        table = pd.DataFrame(rows, columns=columns)
        top_score = float(scores[rows[0]['reference_row']]) if rows else np.nan
        table.attrs.update(processed=processed, matcher_fingerprint=self.fingerprint, scope=self.scope,
                           database=self.database, accepted=bool(rows and rows[0]['accepted_for_modal']),
                           top_score=top_score, section=section.name, ftir_index=int(index))
        return table


def _checked_rank(matcher, ranking, rank):
    if ranking.attrs.get('matcher_fingerprint') != matcher.fingerprint:
        raise ValueError('Run the ranking again for the selected reference database and settings.')
    if not isinstance(rank, (int, np.integer)) or not 1 <= rank <= len(ranking):
        raise ValueError(f'Choose a rank between 1 and {len(ranking)} in the current table.')
    return ranking.iloc[rank - 1]


def _comparison_ylabel(matcher):
    if matcher.scope == 'reflectance':
        return 'Normalized reflection signal (0–1)'
    return 'Normalized signal intensity (shape comparison)'


def _plot_channels(matcher, *curves):
    """Break plotted lines across intentionally masked wavenumber intervals."""
    breaks = np.flatnonzero(np.diff(matcher.grid) > 1.5 * matcher.config.grid_step) + 1
    return [np.insert(arr, breaks, np.nan) for arr in (matcher.grid, *curves)]


def plot_match(matcher, ranking, rank=1):
    row = _checked_rank(matcher, ranking, rank)
    x, unknown, reference = _plot_channels(matcher, ranking.attrs['processed']['normalized'],
                                           matcher.R[int(row.reference_row)])
    fig, (ax, residual) = plt.subplots(2, 1, sharex=True, figsize=(11, 6), height_ratios=(3, 1),
                                      layout='constrained')
    ax.plot(x, unknown, label='Collected FTIR', lw=1.6)
    ax.plot(x, reference, label=f'{row.database} {row.mineral} · {row.reference_id}', lw=1.3)
    ax.fill_between(x, unknown, reference, alpha=.15, label='Difference')
    y_label = _comparison_ylabel(matcher)
    ax.set(xlim=(matcher.config.maximum, matcher.config.minimum), ylim=(-.02, 1.02), ylabel=y_label,
           title=f"{ranking.attrs['section']} · pixel {ranking.attrs['ftir_index']} · "
                 f"rank {rank} · {row.relative_match_percent:.3f}% similarity")
    ax.legend()
    ax.grid(alpha=.2)
    residual.plot(x, unknown - reference, color='#675285', lw=1.1)
    residual.axhline(0, color='0.35', lw=.7)
    residual.set(xlabel='Wavenumber (cm⁻¹)', ylabel='FTIR − reference')
    residual.grid(alpha=.2)
    return fig


def plot_rank_overlays(matcher, ranking, count=3):
    if not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError('Choose a positive number of overlays.')
    _checked_rank(matcher, ranking, 1)
    rows = ranking.head(count)
    fig, panels = plt.subplots(len(rows), 1, figsize=(10, 2.2*len(rows)+1), sharex=True, sharey=True,
                               squeeze=False, layout='constrained')
    y = ranking.attrs['processed']['normalized']
    for ax, row in zip(panels[:, 0], rows.itertuples()):
        x, unknown, ref = _plot_channels(matcher, y, matcher.R[row.reference_row])
        ax.plot(x, unknown, color='#236f89', label='Collected FTIR', lw=1.2)
        ax.plot(x, ref, color='#c26225', label='Reference', lw=1.2)
        ax.set_title(f'{row.rank}. {row.mineral} · {row.database} {row.reference_id} · '
                     f'{row.relative_match_percent:.2f}%', loc='left')
        ax.set(xlim=(matcher.config.maximum, matcher.config.minimum), ylim=(-.02, 1.02))
        ax.grid(alpha=.2)
    panels[0, 0].legend()
    panels[-1, 0].set_xlabel('Wavenumber (cm⁻¹)')
    fig.supylabel(_comparison_ylabel(matcher))
    return fig


def plot_processing(matcher, ranking, rank=1):
    row = _checked_rank(matcher, ranking, rank)
    rec = matcher.library.records[matcher.reference_indices[int(row.reference_row)]]
    ref = process_curve(matcher.grid, matcher.reference_signal(rec), matcher.config)
    pair = [('Collected FTIR', ranking.attrs['processed'], 'Reflection signal'),
            (f'{row.database} {row.mineral} · {row.reference_id}', ref,
             'Reference reflectance' if matcher.scope == 'reflectance' else 'Reference signal')]
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), sharex=True, layout='constrained')
    for col, (name, data, input_label) in enumerate(pair):
        ax = axes[0, col]
        for key, label, style in [('raw', 'Matching input', '-'), ('smooth', 'Smoothed', '-'),
                                  ('baseline', 'Baseline', '--')]:
            x, y = _plot_channels(matcher, data[key])
            ax.plot(x, y, style, label=label, lw=1.15)
        ax.set(title=name, ylabel=input_label)
        ax.legend(fontsize=8)
        x, y = _plot_channels(matcher, data['normalized'])
        axes[1, col].plot(x, y, color='#327587')
        axes[1, col].set(xlabel='Wavenumber (cm⁻¹)', ylabel='Corrected, normalized signal', ylim=(-.02, 1.02))
    for ax in axes.flat:
        ax.set_xlim(matcher.config.maximum, matcher.config.minimum)
        ax.grid(alpha=.2)
    return fig


def plot_score_ranks(ranking):
    if ranking.empty:
        raise ValueError('No comparable references in this ranking.')
    fig, ax = plt.subplots(figsize=(9, max(3, .32*len(ranking)+1.8)), layout='constrained')
    labels = [f'{r.mineral} ({r.database})' for r in ranking.itertuples()]
    bars = ax.barh(labels, ranking.relative_match_percent, color='#327587')
    ax.bar_label(bars, fmt='%.1f%%', padding=3, fontsize=8)
    ax.axvline(100*MATCH_THRESHOLD, ls='--', color='#ac4131', label='90% similarity')
    ax.invert_yaxis()
    ax.set(xlim=(0, 110), xticks=range(0, 101, 20), xlabel='Spectral similarity (%)',
           title='Closest reference minerals')
    ax.legend()
    return fig


# Section and whole-sample spectral proportions
@dataclass
class BulkResult:
    composition: pd.DataFrame
    coverage: dict
    sections: pd.DataFrame
    folder: Path
    records_path: Path | None
    title: str
    database: str
    scope: str


def _result_label(text):
    clean = re.sub(r'[^\w.() -]+', '_', str(text)).strip(' .')
    return clean[:100] or 'unnamed'


def sample_results_folder(catalog, output_root):
    """Stable, readable sample path, including when two inputs share a name."""
    sample_name = catalog.path.stem if catalog.path.is_file() else catalog.path.name
    folder = Path(output_root).expanduser() / (
        _result_label(sample_name) + '__' + digest_object(str(catalog.path.resolve()))[:10])
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _selection_run(matcher, source_key):
    key = digest_object({'format': 1, 'matcher': matcher.fingerprint,
                         'source': source_key, 'database': matcher.database, 'scope': matcher.scope,
                         'threshold': MATCH_THRESHOLD})
    return f'{_result_label(matcher.database)}_{_result_label(matcher.scope)}__{key[:16]}'


def section_results_folder(catalog, section, matcher, output_root):
    if not isinstance(section, Section):
        section = catalog.select(section)
    identifier = _result_label(section.name) + '__' + digest_object(section.selector)[:10]
    folder = (sample_results_folder(catalog, output_root) / 'sections' / identifier /
              _selection_run(matcher, section.fingerprint))
    folder.mkdir(parents=True, exist_ok=True)
    return folder


@contextlib.contextmanager
def _bulk_atomic(target):
    import tempfile
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=target.suffix, delete=False) as file:
        temp = Path(file.name)
    try:
        yield temp
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def _bulk_table(rows, coverage):
    columns = ['mineral', 'matched_spectra', 'percent_all_spectra', 'percent_matched_spectra',
               *(f'{src}_matches' for src in SOURCES)]
    counts = defaultdict(Counter)
    for name, source, count in rows:
        counts[name][source] += int(count)
    total = coverage['matched_spectra']
    indexed = coverage['indexed_spectra']
    if sum(sum(by_source.values()) for by_source in counts.values()) != total:
        raise RuntimeError('Mineral counts and total matches disagree.')
    table = [(name, sum(by_source.values()), 100 * sum(by_source.values()) / indexed,
              100 * sum(by_source.values()) / total, *(by_source[src] for src in SOURCES))
             for name, by_source in counts.items()]
    return pd.DataFrame(sorted(table, key=lambda row: (-row[1], row[0])), columns=columns)


def _bulk_coverage(indexed, processed, scored, matched, scope, n_references):
    unclassified = processed - matched
    status = ('No eligible references in the selected database and comparison mode' if n_references == 0
              else ('Complete' if processed == indexed else 'Partial section'))
    return {
        'indexed_spectra': indexed, 'processed_spectra': processed, 'scored_spectra': scored,
        'matched_spectra': matched, 'at_or_below_threshold': scored - matched,
        'unscorable_spectra': processed - scored, 'unclassified_spectra': unclassified,
        'unassessed_spectra': indexed - processed,
        'matched_percent': 100 * matched / indexed if indexed else 0.,
        'unclassified_percent': 100 * unclassified / indexed if indexed else 0.,
        'comparison_mode': scope, 'eligible_references': n_references, 'status': status,
    }


def plot_modal(result, page=1, per_page=20, denominator='all'):
    """Plot indexed-spectrum fractions or fractions conditional on passing the cutoff."""
    if denominator not in ('all', 'matched'):
        raise ValueError("Use denominator='all' or 'matched'.")
    total = len(result.composition)
    if not isinstance(per_page, int) or per_page <= 0:
        raise ValueError('per_page must be a positive integer.')
    pages = max(1, math.ceil(total / per_page))
    if not isinstance(page, int) or not 1 <= page <= pages:
        raise ValueError(f'Choose a chart page from 1 to {pages}.')
    rows = result.composition.iloc[(page - 1) * per_page : page * per_page]
    c = result.coverage
    unit = ('Exploratory intensity-shape matches' if result.scope == 'exploratory'
            else 'FTIR mineral assignments')
    scale = '% of all mapped spectra' if denominator == 'all' else '% of spectra above 90%'
    heading = f"{result.title} · {unit} ({scale}) · {result.database}"
    if pages > 1:
        heading += f' · page {page}/{pages}'
    detail = (f"{c['matched_spectra']:,} of {c['indexed_spectra']:,} indexed spectra above 90% "
              f"· {c['unclassified_percent']:.2f}% unclassified")
    if c['unassessed_spectra']:
        detail += f" · {c['unassessed_spectra']:,} unassessed"
    fig, ax = plt.subplots(figsize=(11, max(3, 2.1 + .35 * len(rows))), layout='constrained')
    ax.set_title(heading + '\n' + detail, loc='left')
    if rows.empty:
        message = (c['status'] if c['eligible_references'] == 0 else
                   'No spectrum had a best match above 90%.')
        ax.text(.5, .5, message, transform=ax.transAxes, ha='center', va='center', wrap=True)
        ax.set_axis_off()
        return fig
    values = rows['percent_all_spectra' if denominator == 'all' else 'percent_matched_spectra']
    color = '#96603a' if result.scope == 'exploratory' else '#26788b'
    bars = ax.barh(rows['mineral'], values, color=color, height=.65)
    ax.set_ylim(len(rows) - .4, -.6)
    ax.set_xlim(0, max(values) * 1.20)
    ax.bar_label(bars, labels=[f'{x:.2f}%' if x >= .01 else '<0.01%' for x in values], padding=4)
    ax.set_xlabel('Percent of all mapped spectra (all indexed pixels)' if denominator == 'all'
                  else 'Percent of spectra with similarity above 90%')
    ax.set_axisbelow(True)
    ax.grid(axis='x', alpha=.2)
    return fig


def _export_bulk(report, provenance, chart_denominator):
    exploratory = report.scope == 'exploratory'
    basename = 'exploratory_shape_matches' if exploratory else 'modal_composition'
    tables = {basename + '.csv': report.composition, 'coverage.csv': pd.DataFrame([report.coverage]),
              'section_counts.csv': report.sections}
    for name, table in tables.items():
        with _bulk_atomic(report.folder / name) as temp:
            table.to_csv(temp, index=False)
    # The normal PDF always uses the all-indexed denominator. An optional second PDF
    # makes percentages among accepted matches available without replacing that audit.
    denominators = ['all', 'matched'] if chart_denominator == 'matched' else ['all']
    for denom in denominators:
        suffix = '_among_matches' if denom == 'matched' else ''
        with _bulk_atomic(report.folder / (basename + suffix + '.pdf')) as temp:
            with PdfPages(temp) as pdf:
                for page in range(1, max(1, math.ceil(len(report.composition) / 20)) + 1):
                    fig = plot_modal(report, page=page, denominator=denom)
                    try:
                        pdf.savefig(fig)
                    finally:
                        plt.close(fig)
    with _bulk_atomic(report.folder / 'run_metadata.json') as temp:
        temp.write_text(json.dumps(provenance, indent=2, default=str), encoding='utf-8')


def _bulk_metadata(matcher):
    return {'database': matcher.database, 'comparison_mode': matcher.scope,
            'matcher_fingerprint': matcher.fingerprint, 'match_settings': asdict(matcher.config),
            'eligible_references': len(matcher.reference_indices),
            'assignment_rule': f'Highest eligible unrounded score strictly greater than {MATCH_THRESHOLD:.2f}',
            'denominator': 'All indexed spectra, one equal count per spectrum. Physical overlap and pixel area are unverified.',
            'interpretation': ('Exploratory matches to scaled reference intensity'
                               if matcher.scope == 'exploratory' else 'Reflectance-based spectral assignments')}


def _bulk_checkpoint(conn, section, matcher, metadata):
    with conn:
        conn.execute('BEGIN IMMEDIATE')
        conn.execute('CREATE TABLE IF NOT EXISTS metadata (id INTEGER PRIMARY KEY, payload TEXT NOT NULL)')
        conn.execute('CREATE TABLE IF NOT EXISTS reference_catalog (reference_row INTEGER PRIMARY KEY, '
                     'source TEXT NOT NULL, reference_id TEXT NOT NULL, mineral TEXT NOT NULL, filename TEXT NOT NULL)')
        conn.execute('CREATE TABLE IF NOT EXISTS pixels (idx INTEGER PRIMARY KEY, reference_row INTEGER '
                     'REFERENCES reference_catalog(reference_row), score REAL, read_error TEXT, '
                     'CHECK ((score BETWEEN 0 AND 1 AND score IS NOT NULL AND reference_row IS NOT NULL '
                     'AND read_error IS NULL) OR (score IS NULL AND reference_row IS NULL AND read_error IS NOT NULL)))')
        payload = json.dumps(metadata, sort_keys=True, default=str)
        existing = conn.execute('SELECT payload FROM metadata WHERE id=1').fetchone()
        if existing:
            if existing[0] != payload:
                raise ValueError(f'Saved checkpoint metadata differ for {section.selector}.')
            return
        conn.execute('INSERT INTO metadata VALUES (1, ?)', (payload,))
        rows = []
        for col, i in enumerate(matcher.reference_indices):
            ref = matcher.library.records[i]
            rows.append((col, ref['source'], str(ref['reference_id']), ref['mineral'], ref['filename']))
        conn.executemany('INSERT INTO reference_catalog VALUES (?, ?, ?, ?, ?)', rows)


def _bulk_prepare_pixel(task):
    index, filename, payload, config, grid = task
    try:
        if filename.lower().endswith('.spa'):
            data, meta = read_spa_bytes(payload, config.spa_reader)
        else:
            data, meta = read_text_spectrum(payload), {}
        curve = prepare_unknown(data, meta, grid, config)
        return index, {'normalized': curve['normalized'], 'derivative': curve['derivative']}, None
    except (ValueError, OSError, EOFError, UnicodeError, struct.error, zipfile.BadZipFile) as exc:
        return index, None, str(exc)


def _bulk_batch(section, matcher, indices, pool, workers):
    tasks, result = [], []
    for i in indices:
        try:
            payload = section.raw_bytes(i)
        except (OSError, EOFError, zipfile.BadZipFile) as exc:
            result.append((i, None, None, str(exc)))
        else:
            tasks.append((i, section.names[i], payload, matcher.config, matcher.grid))
    prepared = (map(_bulk_prepare_pixel, tasks) if pool is None else
                pool.map(_bulk_prepare_pixel, tasks, chunksize=max(1, len(tasks) // (4 * workers))))
    pixels, curves = [], []
    for index, curve, error in prepared:
        if curve is None:
            result.append((index, None, None, error or 'Unreadable spectrum'))
        else:
            pixels.append(index)
            curves.append(curve)
    if curves:
        scores = matcher.score_batch(curves)[0]
        best = np.argmax(scores, axis=1)
        for index, col, value in zip(pixels, best, scores[np.arange(len(best)), best]):
            if np.isfinite(value):
                result.append((index, int(col), float(np.clip(value, 0., 1.)), None))
            else:
                result.append((index, None, None, 'Insufficient shared spectral coverage'))
    return result


def _bulk_score_section(conn, section, matcher, limit, batch_size, workers, show_progress):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    count, low, high = conn.execute('SELECT count(*), min(idx), max(idx) FROM pixels').fetchone()
    if count > len(section) or (count and (low != 0 or high != count - 1)):
        raise ValueError('Checkpoint has missing or unexpected spectrum indices.')
    start_at = min(count, limit)
    pool = (ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'))
            if workers and start_at < limit else contextlib.nullcontext(None))
    with pool as executor, progress(total=limit, initial=start_at, desc=section.name, unit='spectra',
                                    disable=not show_progress) as bar:
        for start in range(start_at, limit, batch_size):
            rows = _bulk_batch(section, matcher, range(start, min(start + batch_size, limit)), executor, workers)
            with conn:
                conn.executemany('INSERT INTO pixels VALUES (?, ?, ?, ?) ON CONFLICT(idx) DO NOTHING', rows)
            bar.update(len(rows))


def run_section(catalog, section_selector, matcher, output_root, *, batch_size=256, workers=0,
                show_progress=True, max_spectra=None, chart_denominator='all', acquisition_background=None):
    """Score one section, resuming matching batches if input files and settings agree."""
    if chart_denominator not in ('all', 'matched'):
        raise ValueError("Use chart_denominator='all' or 'matched'.")
    if not isinstance(batch_size, int) or batch_size <= 0 or not isinstance(workers, int) or workers < 0:
        raise ValueError('Use a positive integer batch size and nonnegative integer workers.')
    if max_spectra is not None and (not isinstance(max_spectra, int) or max_spectra < 1):
        raise ValueError('Use a positive integer max_spectra or None to score the entire section.')
    section = section_selector if isinstance(section_selector, Section) else catalog.select(section_selector)
    limit = len(section) if max_spectra is None else min(len(section), max_spectra)
    folder = section_results_folder(catalog, section, matcher, output_root)
    database = folder / 'scores.sqlite'
    metadata = dict(_bulk_metadata(matcher), section=section.name, selector=section.selector,
                    section_fingerprint=section.fingerprint, indexed_spectra=len(section))
    with contextlib.closing(sqlite3.connect(database, timeout=120)) as conn:
        conn.execute('PRAGMA foreign_keys=ON')
        _bulk_checkpoint(conn, section, matcher, metadata)
        if matcher.reference_indices:
            _bulk_score_section(conn, section, matcher, limit, batch_size, workers, show_progress)
        processed, scored, matched = conn.execute(
            'SELECT count(*), count(score), count(CASE WHEN score > ? THEN 1 END) FROM pixels WHERE idx < ?',
            (MATCH_THRESHOLD, limit)).fetchone()
        if matcher.reference_indices and processed != limit:
            raise RuntimeError(f'Incomplete checkpoint for {section.selector}.')
        rows = conn.execute('SELECT r.mineral, r.source, count(*) FROM pixels p JOIN reference_catalog r '
                            'USING(reference_row) WHERE p.idx < ? AND p.score > ? '
                            'GROUP BY r.mineral, r.source', (limit, MATCH_THRESHOLD)).fetchall()
    coverage = _bulk_coverage(len(section), processed, scored, matched, matcher.scope,
                              len(matcher.reference_indices))
    if limit < len(section):
        folder = folder / f'preview_first_{limit}'
        folder.mkdir(exist_ok=True)
    sections = pd.DataFrame([{'section': section.name, 'selector': section.selector, **coverage}])
    result = BulkResult(_bulk_table(rows, coverage), coverage, sections, folder, database, section.name,
                        matcher.database, matcher.scope)
    _export_bulk(result, dict(metadata, requested_spectra=limit, acquisition=acquisition_metadata(matcher.config, acquisition_background)), chart_denominator)
    return result


def run_whole_sample(catalog, matcher, output_root, *, batch_size=256, workers=0,
                     show_progress=True, chart_denominator='all', acquisition_background=None):
    """Pool unique indexed observations across every section under a single sample input."""
    records, counts = [], Counter()
    for section in progress(catalog.sections, desc='Whole sample', unit='section', disable=not show_progress):
        report = run_section(catalog, section, matcher, output_root, batch_size=batch_size, workers=workers,
                             show_progress=show_progress, chart_denominator=chart_denominator,
                             acquisition_background=acquisition_background)
        records.append({'section': section.name, 'selector': section.selector,
                        'results_folder': str(report.folder), **report.coverage})
        for row in report.composition.itertuples(index=False):
            for source in SOURCES:
                counts[row.mineral, source] += getattr(row, source + '_matches')
    sections = pd.DataFrame(records)
    tallies = sections[['indexed_spectra', 'processed_spectra', 'scored_spectra', 'matched_spectra']].sum()
    coverage = _bulk_coverage(*map(int, tallies), matcher.scope, len(matcher.reference_indices))
    identifiers = [(s.selector, s.fingerprint) for s in catalog.sections]
    folder = sample_results_folder(catalog, output_root) / 'whole_sample' / _selection_run(matcher, identifiers)
    folder.mkdir(parents=True, exist_ok=True)
    composition = _bulk_table([(name, src, n) for (name, src), n in counts.items() if n], coverage)
    result = BulkResult(composition, coverage, sections, folder, None, catalog.path.name,
                        matcher.database, matcher.scope)
    _export_bulk(result, dict(_bulk_metadata(matcher), sample=str(catalog.path), sections=identifiers,
                              acquisition=acquisition_metadata(matcher.config, acquisition_background)),
                 chart_denominator)
    return result



class PixelGeometry:
    """Exact axis-aligned footprints in one shared coordinate system.

    CSV columns: section, spectrum_index, x_min, y_min, width, height.
    'section' is the exact selector shown in the inventory. Coordinates and sizes
    use one consistent unit. Index order must match the actual acquisition order;
    this program never infers positions from numeric filenames. Rotated footprints
    require prior spatial registration outside this axis-aligned implementation.
    """
    def __init__(self,path,sections):
        self.path = Path(path).expanduser()
        with self.path.open('rb') as source:
            digest = hashlib.sha256()
            for chunk in iter(lambda: source.read(1024 * 1024), b''):
                digest.update(chunk)
            self.fingerprint = digest.hexdigest()
        df = pd.read_csv(self.path, keep_default_na=False, dtype={'section': str})
        required={'section','spectrum_index','x_min','y_min','width','height'}
        if not required.issubset(df.columns): raise ValueError('Geometry CSV requires: '+', '.join(sorted(required)))
        df['section']=df.section.astype(str)
        for col in required-{'section'}:
            df[col]=pd.to_numeric(df[col],errors='raise')
        if not np.isfinite(df[list(required-{'section'})].to_numpy(float)).all(): raise ValueError('Geometry contains missing/nonfinite coordinates.')
        if (df[['width','height']]<=0).any().any(): raise ValueError('Footprint sizes must be positive.')
        if not np.equal(df.spectrum_index,np.floor(df.spectrum_index)).all(): raise ValueError('Spectrum indices must be integers.')
        if df.duplicated(['section','spectrum_index']).any(): raise ValueError('Duplicate geometry rows.')
        if set(df.section)!=set(s.selector for s in sections): raise ValueError('Geometry section names do not match this sample inventory exactly.')
        self.by_section={}
        for s in sections:
            part=df[df.section==s.selector].sort_values('spectrum_index')
            if not np.array_equal(part.spectrum_index.to_numpy(),np.arange(len(s))):
                raise ValueError(f'Geometry must cover every indexed spectrum in {s.selector}.')
            self.by_section[s.selector]=part[['x_min','y_min','width','height']].to_numpy(float)
        self.bin_size=float(max(df.width.max(),df.height.max()))


class FootprintUnion:
    """Spatial hash + exact rectangle subtraction, deterministic first-observed ownership.

    A later overlapping pixel contributes only its previously uncounted area.
    Ownership is geometric and never chosen according to classification outcome.
    Handles partial overlaps, different pixel sizes and repeated sections.
    """
    def __init__(self,bin_size):
        if not np.isfinite(bin_size) or bin_size<=0: raise ValueError('Invalid spatial bin size.')
        self.bin_size=bin_size;self.bins=defaultdict(list);self.rectangles=[]
    def _keys(self,r):
        x0,y0,x1,y1=r;b=self.bin_size
        return [(x,y) for x in range(math.floor(x0/b),math.floor(np.nextafter(x1,-np.inf)/b)+1)
                       for y in range(math.floor(y0/b),math.floor(np.nextafter(y1,-np.inf)/b)+1)]
    @staticmethod
    def _subtract(a,b):
        x0,y0,x1,y1=a;u0,v0,u1,v1=b
        l,r=max(x0,u0),min(x1,u1);bottom,top=max(y0,v0),min(y1,v1)
        if l>=r or bottom>=top: return [a]
        pieces=[(x0,y0,l,y1),(r,y0,x1,y1),(l,y0,r,bottom),(l,top,r,y1)]
        return [p for p in pieces if p[2]>p[0] and p[3]>p[1]]
    def add(self,x,y,width,height):
        rect=(x,y,x+width,y+height);keys=self._keys(rect)
        candidates=set(i for k in keys for i in self.bins.get(k,()))
        pieces=[rect]
        for i in sorted(candidates):
            pieces=[part for p in pieces for part in self._subtract(p,self.rectangles[i])]
            if not pieces: break
        area=sum((p[2]-p[0])*(p[3]-p[1]) for p in pieces)
        if area>0:
            index=len(self.rectangles);self.rectangles.append(rect)
            for k in keys:self.bins[k].append(index)
        return area


def _pixel_areas(value,length):
    a=np.asarray(value,float)
    if a.ndim==0:
        if not np.isfinite(a) or a<=0: raise ValueError('Pixel area must be finite and positive.')
        return float(a)
    if a.shape!=(length,) or not np.isfinite(a).all() or (a<=0).any():
        raise ValueError(f'Per-pixel areas must contain {length} finite positive values in spectrum-index order.')
    return a


def write_geometry_template(catalog,path,limit_per_section=None):
    """Create blank coordinate rows; never invent map locations or pixel sizes."""
    import csv
    path=Path(path)
    if path.exists(): raise FileExistsError('Will not overwrite an existing geometry file.')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['section','spectrum_index','filename','x_min','y_min','width','height'])
        for s in catalog.sections:
            for i in range(len(s) if limit_per_section is None else min(len(s),limit_per_section)):
                w.writerow([s.selector,i,s.names[i],'','','',''])
    return path




def _area_chart(table, summary, title, page):
    pages = max(1, math.ceil(len(table) / 20))
    if not isinstance(page, int) or not 1 <= page <= pages:
        raise ValueError(f'Choose an area chart page from 1 to {pages}.')
    rows = table.iloc[(page - 1) * 20:page * 20]
    fig, ax = plt.subplots(figsize=(11, max(3, 2.2 + .35 * len(rows))), layout='constrained')
    description = ('exploratory intensity-shape matches' if summary['comparison_mode'] == 'exploratory'
                   else 'FTIR mineral assignments')
    ax.set_title(f"{title} · {description} · {summary['database']}\n"
                 f"{summary['area_basis']} · {summary['percent_area_matched']:.2f}% matched "
                 f"· {summary['percent_area_unassessed']:.2f}% unassessed · page {page}/{pages}", loc='left')
    if rows.empty:
        ax.text(.5, .5, 'No positive-area assignments above 90%.',
                ha='center', va='center', transform=ax.transAxes)
        ax.set_axis_off()
        return fig
    vals = rows['percent_all_area']
    bars = ax.barh(rows['mineral'], vals, height=.65,
                   color='#96603a' if summary['comparison_mode'] == 'exploratory' else '#26788b')
    ax.set_ylim(len(rows) - .4, -.6)
    ax.set_xlim(0, vals.max() * 1.20)
    ax.bar_label(bars, labels=[f'{val:.2f}%' if val >= .01 else '<0.01%' for val in vals], padding=4)
    ax.set_xlabel('Percent of all indexed footprint area')
    ax.set_axisbelow(True)
    ax.grid(axis='x', alpha=.2)
    return fig


def export_weighted_composition(catalog, result, *, geometry_csv=None, pixel_areas=None,
                                nonoverlapping_confirmed=False, area_unit='µm²', page=1):
    """Write optional area-weighted reports using the same per-pixel winners as the count chart.

    A geometry file describes the complete sample. A scalar pixel area can apply to
    all included sections. Per-section areas use exact inventory selectors and each
    value can be a scalar or a full vector in acquisition order. Without registered
    geometry, unconfirmed overlaps are explicitly included in summed footprint area.
    """
    if (geometry_csv is None) == (pixel_areas is None):
        raise ValueError('Set one source of pixel area: GEOMETRY_CSV or PIXEL_AREAS.')
    geometry = PixelGeometry(geometry_csv, catalog.sections) if geometry_csv is not None else None
    footprint_union = FootprintUnion(geometry.bin_size) if geometry is not None else None
    if geometry is not None:
        basis = 'Unique mapped area (first observed footprint owns overlaps)'
    elif nonoverlapping_confirmed:
        basis = 'Mapped area from confirmed nonoverlapping footprints'
    else:
        basis = 'Summed acquisition area (possible overlap counted)'
    sections = {section.selector: section for section in catalog.sections}
    selected = result.sections['selector'].tolist()
    if isinstance(pixel_areas, dict):
        missing = set(selected) - set(pixel_areas)
        extra = set(pixel_areas) - set(sections)
        if missing or extra:
            raise ValueError(f'Check PIXEL_AREAS inventory selectors: missing {sorted(missing)}, unknown {sorted(extra)}.')
    by_mineral = Counter()
    section_totals = []
    weights_id = {}
    for entry in result.sections.itertuples(index=False):
        section = sections[entry.selector]
        length = len(section)
        processed = int(entry.processed_spectra)
        if length != entry.indexed_spectra or not 0 <= processed <= length:
            raise ValueError(f'Inventory size differs from the report for {section.selector}.')
        if geometry is not None:
            rectangles = geometry.by_section[section.selector]
            weights = np.fromiter((footprint_union.add(*rect) for rect in progress(
                rectangles, desc=section.name + ' · footprint areas', unit='pixel')), dtype=float)
        else:
            value = pixel_areas[entry.selector] if isinstance(pixel_areas, dict) else pixel_areas
            weights = _pixel_areas(value, length)
            weights_id[section.selector] = (weights if np.isscalar(weights) else
                                            hashlib.sha256(weights.astype('<f8').tobytes()).hexdigest())
        if np.isscalar(weights):
            total_area, processed_area = length * weights, processed * weights
        else:
            total_area, processed_area = weights.sum(dtype=float), weights[:processed].sum(dtype=float)
        db_path = result.records_path if result.records_path is not None else Path(entry.results_folder) / 'scores.sqlite'
        accepted_count = 0
        accepted_area = 0.
        query = ('SELECT p.idx, r.mineral FROM pixels p JOIN reference_catalog r USING(reference_row) '
                 'WHERE p.idx < ? AND p.score > ? ORDER BY p.idx')
        with contextlib.closing(sqlite3.connect(Path(db_path).resolve().as_uri() + '?mode=ro', uri=True)) as conn:
            for index, mineral in conn.execute(query, (processed, MATCH_THRESHOLD)):
                weight = weights if np.isscalar(weights) else float(weights[index])
                if weight > 0:
                    by_mineral[mineral] += weight
                    accepted_area += weight
                accepted_count += 1
        if accepted_count != entry.matched_spectra:
            raise ValueError(f'Accepted-pixel tally differs from the report for {section.selector}.')
        section_totals.append({'selector': entry.selector, 'indexed_area': total_area,
                               'processed_area': processed_area, 'matched_area': accepted_area,
                               'unassessed_area': max(0., total_area - processed_area),
                               'unclassified_area': max(0., processed_area - accepted_area)})
    areas = pd.DataFrame(section_totals)
    coverage = areas.drop(columns=['selector']).sum().to_dict()
    total_area, matched_area = coverage['indexed_area'], coverage['matched_area']
    if not np.isfinite(total_area) or total_area <= 0:
        raise ValueError('Indexed footprints must have a positive finite total area.')
    coverage.update({'area_basis': basis, 'area_unit': str(area_unit), 'database': result.database,
                     'comparison_mode': result.scope, 'percent_area_matched': 100 * matched_area / total_area,
                     'percent_area_unassessed': 100 * coverage['unassessed_area'] / total_area,
                     'geometry_sha256': geometry.fingerprint if geometry is not None else None})
    ordered = sorted(by_mineral.items(), key=lambda row: (-row[1], row[0]))
    table = pd.DataFrame([(name, area, 100 * area / total_area, 100 * area / matched_area)
                          for name, area in ordered], columns=['mineral', 'matched_area',
                                                              'percent_all_area', 'percent_matched_area'])
    method_id = digest_object({'basis': basis, 'unit': str(area_unit), 'weights': weights_id,
                               'geometry': coverage['geometry_sha256']})
    folder = result.folder / ('area_weighted__' + method_id[:12])
    folder.mkdir(exist_ok=True)
    figure = _area_chart(table, coverage, result.title, page)
    for name, data in [('mineral_areas.csv', table), ('area_coverage.csv', pd.DataFrame([coverage])),
                       ('section_areas.csv', areas)]:
        with _bulk_atomic(folder / name) as temp:
            data.to_csv(temp, index=False)
    with _bulk_atomic(folder / 'mineral_areas.pdf') as temp:
        with PdfPages(temp) as pdf:
            for number in range(1, max(1, math.ceil(len(table) / 20)) + 1):
                chart = figure if number == page else _area_chart(table, coverage, result.title, number)
                try:
                    pdf.savefig(chart)
                finally:
                    if chart is not figure:
                        plt.close(chart)
    return figure



def compare_named_mineral(section, index, mineral, matchers):
    """Inspect the best reference for an exact mineral name in each selected comparison.

    Each reported rank uses all scorable distinct mineral names in that source and
    scope. The lookup is independent of the top-N display and modal assignments.
    """
    if not isinstance(mineral, str) or not mineral.strip():
        raise ValueError('Enter a mineral name from the reference inventory.')
    mineral = mineral.strip()
    key = mineral.removesuffix(' (group/series)').casefold()
    rows, panels = [], []
    for matcher in matchers:
        source = matcher.database
        ranking = matcher.rank_spectrum(section, index, top_n=max(1, len(matcher.reference_indices)))
        matches = ranking[ranking['mineral'].str.strip().str.casefold().str.removesuffix(' (group/series)') == key]
        row = dict(mineral=mineral, database=source, scope=matcher.scope, rank=None,
                   ranked_minerals=len(ranking), reference_id=None, relative_match_percent=None,
                   measurement_type=None, coverage_percent=None, filename=None, status='')
        chosen = None
        if matches.empty:
            inventory = matcher.reference_inventory
            candidates = inventory if inventory.empty else inventory[
                inventory['mineral'].str.strip().str.casefold().str.removesuffix(' (group/series)') == key]
            if candidates.empty:
                row['status'] = 'Mineral absent from this library'
            elif not candidates['eligible_for_matching'].any():
                reasons = candidates['rejection_reason'].dropna().drop_duplicates()
                row['status'] = 'Reference unavailable for this comparison. ' + ' '.join(reasons)
            else:
                row['status'] = 'Reference has insufficient shared coverage with this pixel'
        else:
            best = matches.iloc[0]
            chosen = int(best['reference_row'])
            for field in ('mineral', 'database', 'rank', 'reference_id', 'relative_match_percent',
                          'measurement_type', 'coverage_percent', 'filename'):
                row[field] = best[field]
            row['status'] = 'Scored'
        rows.append(row)
        panels.append((matcher, ranking.attrs['processed']['normalized'], chosen))
    if not rows:
        raise ValueError('Select at least one reference library for the named comparison.')
    fig, axes = plt.subplots(len(panels), 1, sharex=True, figsize=(11, 3.1 * len(panels) + .8),
                             squeeze=False, layout='constrained')
    for ax, (matcher, observed, chosen), row in zip(axes[:, 0], panels, rows):
        x, y = _plot_channels(matcher, observed)
        ax.plot(x, y, lw=1.4, color='#236f89', label='Input FTIR · normalized reflection signal')
        scope_label = 'reflectance comparison' if matcher.scope == 'reflectance' else 'exploratory shape comparison'
        title = f"{row['database']} · {scope_label}"
        if chosen is None:
            ax.text(.02, .93, row['status'], va='top', transform=ax.transAxes, wrap=True,
                    bbox={'facecolor':'white', 'alpha':.88, 'edgecolor':'none'})
        else:
            x, ref = _plot_channels(matcher, matcher.R[chosen])
            reference_kind = 'normalized reflectance' if matcher.scope == 'reflectance' else 'normalized infrared intensity'
            ax.plot(x, ref, lw=1.2, color='#b86628', label=f"{row['database']} {row['reference_id']} · {reference_kind}")
            title += (f" · rank {row['rank']} of {row['ranked_minerals']} minerals"
                      f" · {row['relative_match_percent']:.2f}% similarity")
        ax.set_title(title, loc='left')
        ax.set(ylabel='Normalized intensity (0–1)', ylim=(-.03, 1.03))
        ax.grid(alpha=.2)
        ax.legend(loc='lower left', fontsize=8)
    axes[-1, 0].set(xlabel='Wavenumber (cm⁻¹)',
                     xlim=(max(m.config.maximum for m, _, _ in panels), min(m.config.minimum for m, _, _ in panels)))
    fig.suptitle(f'{mineral} · {section.name} · measured spectrum {index}')
    table = pd.DataFrame(rows)
    table['rank'] = table['rank'].astype('Int64')
    return table, fig




def acquisition_metadata(config, background=None):
    """Record how the measured signal was acquired, independently of its SPA display label."""
    bg = str(background).strip() if background is not None else ''
    simulated = (bg == 'synthetic')
    return {'acquisition_mode': 'simulation' if simulated else 'reflection (user supplied)',
            'detector': 'none' if simulated else 'unspecified',
            'reflection_background': bg or 'unknown', 'input_representation': config.input_representation,
            'usgs_native_resolution_cm': NIC4_RESOLUTION_CM,
            'reference_target_resolution_cm': config.reference_target_resolution_cm}


def save_named_comparison(table, figure, folder):
    """Export a point inspection without changing a pixel assignment."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with _bulk_atomic(folder / 'named_mineral.csv') as temp:
        table.to_csv(temp, index=False)
    with _bulk_atomic(folder / 'named_mineral.png') as temp:
        figure.savefig(temp, dpi=160, bbox_inches='tight')
    return folder


def preview_spectrum(catalog, section_selector, index, config, output_root):
    """Process one reflectance spectrum without a reference library or assignments."""
    check_processing_dependencies(config)
    section = catalog.select(section_selector)
    data, metadata = section.read(index, config.spa_reader)
    grid = comparison_grid(config)
    processed = prepare_unknown(data, metadata, grid, config)
    frame = pd.DataFrame({'wavenumber_cm-1': grid, **{
        key: processed[key] for key in
        ('raw', 'smooth', 'baseline', 'corrected', 'normalized', 'derivative', 'valid')}})
    key = digest_object([section.selector, section.fingerprint, asdict(config), MODULE_SHA256])[:12]
    folder = sample_results_folder(catalog, output_root) / 'preview' / key / f'pixel_{index}'
    folder.mkdir(parents=True, exist_ok=True)
    with _bulk_atomic(folder / 'processed_spectrum.csv') as temp:
        frame.to_csv(temp, index=False)
    details = dict(filename=section.names[index], section=section.selector, pixel_index=index,
                   config=asdict(config), coverage=processed['coverage'], software=SOFTWARE_VERSION)
    with _bulk_atomic(folder / 'processing.json') as temp:
        temp.write_text(json.dumps(details, indent=2, default=str), encoding='utf-8')
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(10, 6), layout='constrained')
    top.plot(grid, frame.raw, color='#8494a7', lw=1, label='Resampled')
    top.plot(grid, frame.smooth, color='#12695b', lw=1.3, label='Smoothed')
    top.plot(grid, frame.baseline, color='#a4491f', ls='--', label='Baseline')
    top.set(title=Path(section.names[index]).name, ylabel='Reflectance (fraction)')
    top.legend()
    bottom.plot(grid, frame.normalized, color='#174e79')
    bottom.set(xlim=(config.maximum, config.minimum), xlabel='Wavenumber (cm⁻¹)',
               ylabel='Corrected, normalized')
    for ax in (top, bottom):
        ax.grid(alpha=.2)
    with _bulk_atomic(folder / 'processed_spectrum.png') as temp:
        fig.savefig(temp, dpi=160)
    return folder, fig


def main(argv=None):
    """CLI for the same four-source matcher used by the notebook."""
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    for source in SOURCES:
        parser.add_argument('--'+source.lower(), type=Path, help=f'{source} ZIP or extracted folder')
    parser.add_argument('--sample', type=Path, required=True, help='One SPA or CSV, sample folder or mapped ZIP')
    parser.add_argument('--section', default='0', help='Section index or exact selector')
    parser.add_argument('--index', type=int, default=0, help='Pixel index within the section')
    parser.add_argument('--run', choices=('preview','point','section','whole'), default='point',
                        help='Use preview to process one spectrum without mineral references.')
    parser.add_argument('--input-representation', choices=('reflection_percent','reflectance_ratio'),
                        default='reflection_percent', help='Reflectance units in the sample, default percent')
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--reflection-background', default='unknown')
    args = parser.parse_args(argv)
    available = [s for s in SOURCES if getattr(args,s.lower()) is not None]
    root = args.output_root or Path.cwd() / 'results'
    config = MatchConfig(input_representation=args.input_representation)
    selector = int(args.section) if args.section.isdecimal() else args.section
    if args.run == 'preview':
        with SampleCatalog(args.sample) as catalog:
            folder, fig = preview_spectrum(catalog, selector, args.index, config, root)
            plt.close(fig)
        print('Saved processed spectrum in', folder)
        return
    if not available:
        parser.error('Use --run preview without references. For matching, provide --usgs, --iris, '
                     '--mendeley or --csiro. Use --synthetic only for the demo.')
    if 'Synthetic' in available:
        args.reflection_background = 'synthetic'
    libs = [load_reference_library(getattr(args,s.lower()),s) for s in available]
    for lib in libs:
        export_reference_inventory(lib, root)
    matcher = ReflectanceMatcher(libs, config)
    with SampleCatalog(args.sample) as catalog:
        if args.run == 'point':
            section = catalog.select(selector)
            ranked = matcher.rank_spectrum(section, args.index, 15)
            folder = section_results_folder(catalog,section,matcher,root) / 'points' / f'pixel_{args.index}'
            folder.mkdir(parents=True, exist_ok=True)
            with _bulk_atomic(folder/'ranked_minerals.csv') as path:
                ranked.to_csv(path,index=False)
            if not ranked.empty:
                fig = plot_match(matcher,ranked)
                with _bulk_atomic(folder/'match_rank_1.png') as path:
                    fig.savefig(path,dpi=160)
                plt.close(fig)
                print(ranked[['rank','mineral','database','relative_match_percent','accepted_for_modal']].to_string(index=False))
                if not ranked.attrs['accepted']:
                    print('Unclassified. No candidate exceeded the similarity threshold.')
            else:
                print('No comparable references. Check the input range and reference coverage.')
        else:
            options = dict(workers=args.workers, batch_size=args.batch_size,
                           acquisition_background=args.reflection_background)
            report = (run_section(catalog,selector,matcher,root,**options) if args.run=='section'
                      else run_whole_sample(catalog,matcher,root,**options))
            folder = report.folder
            print(report.coverage)
        print('Saved results in', folder)


if __name__ == '__main__':
    main()
