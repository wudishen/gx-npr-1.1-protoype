import numpy as np
import pyopencl as cl
import glfw
from OpenGL.GL import *
from OpenGL.GL.shaders import compileProgram, compileShader  # Added for shaders
from scipy.optimize import minimize

# Define cube vertices
vertices = np.array([
    [0.000000, 1.404183, -0.4627160], # Point 0
    [0.000000, 1.341040, -0.4115200], # Point 1
    [0.007092, 1.341676, -0.4112320],
    [0.013912, 1.343560, -0.4103770],
    [0.020197, 1.346620, -0.4089890],
    [0.025706, 1.350737, -0.4071220],
    [0.030227, 1.355754, -0.4048460],
    [0.033587, 1.361477, -0.4022490],
    [0.035655, 1.367688, -0.3994320],
    [0.036354, 1.374147, -0.3965020],
    [0.035655, 1.380606, -0.3935720],
    [0.033587, 1.386816, -0.3907550],
    [0.030227, 1.392540, -0.3881580],
    [0.025706, 1.397557, -0.3858830],
    [0.020197, 1.401674, -0.3840150],
    [0.013912, 1.404734, -0.3826270],
    [0.007092, 1.406618, -0.3817720],
    [0.000000, 1.407254, -0.3814840],
    [-0.007092, 1.406618, -0.381772],
    [-0.013912, 1.404734, -0.382627],
    [-0.020197, 1.401674, -0.384015],
    [-0.025706, 1.397557, -0.385883],
    [-0.030227, 1.392540, -0.388158],
    [-0.033587, 1.386816, -0.390755],
    [-0.035655, 1.380606, -0.393572],
    [-0.036354, 1.374147, -0.396502],
    [-0.035655, 1.367688, -0.399432],
    [-0.033587, 1.361477, -0.402249],
    [-0.030227, 1.355754, -0.404846],
    [-0.025706, 1.350737, -0.407122],
    [-0.020197, 1.346620, -0.408989],
    [-0.013912, 1.343560, -0.410377],
    [-0.007092, 1.341676, -0.411232],
    [0.000000, 1.290927, -0.3493210], # Point 33
    [0.012047, 1.292007, -0.3488300],
    [0.023631, 1.295207, -0.3473790],
    [0.034306, 1.300404, -0.3450210],
    [0.043664, 1.307397, -0.3418490],
    [0.051343, 1.315919, -0.3379830],
    [0.057049, 1.325641, -0.3335730],
    [0.060563, 1.336190, -0.3287880],
    [0.061750, 1.347161, -0.3238110],
    [0.060563, 1.358132, -0.3188340],
    [0.057049, 1.368681, -0.3140490],
    [0.051343, 1.378403, -0.3096390],
    [0.043664, 1.386924, -0.3057730],
    [0.034306, 1.393918, -0.3026010],
    [0.023631, 1.399114, -0.3002430],
    [0.012047, 1.402314, -0.2987920],
    [0.000000, 1.403395, -0.2983020],
    [-0.012047, 1.402314, -0.298792],
    [-0.023631, 1.399114, -0.300243],
    [-0.034306, 1.393918, -0.302601],
    [-0.043664, 1.386924, -0.305773],
    [-0.051343, 1.378403, -0.309639],
    [-0.057049, 1.368681, -0.314049],
    [-0.060563, 1.358132, -0.318834],
    [-0.061750, 1.347161, -0.323811],
    [-0.060563, 1.336190, -0.328788],
    [-0.057049, 1.325641, -0.333573],
    [-0.051343, 1.315919, -0.337983],
    [-0.043664, 1.307397, -0.341849],
    [-0.034306, 1.300404, -0.345021],
    [-0.023631, 1.295207, -0.347379],
    [-0.012047, 1.292007, -0.348830],
    [0.000000, 1.226567, -0.2590410],# Point 66
    [0.017398, 1.228127, -0.2583330],
    [0.034128, 1.232749, -0.2562360],
    [0.049546, 1.240254, -0.2528320],
    [0.063060, 1.250354, -0.2482500],
    [0.074151, 1.262661, -0.2426670],
    [0.082392, 1.276702, -0.2362980],
    [0.087467, 1.291937, -0.2293870],
    [0.089180, 1.307782, -0.2221990],
    [0.087467, 1.323626, -0.2150120],
    [0.082392, 1.338861, -0.2081010],
    [0.074151, 1.352902, -0.2017310],
    [0.063060, 1.365209, -0.1961480],
    [0.049546, 1.375309, -0.1915670],
    [0.034128, 1.382814, -0.1881620],
    [0.017398, 1.387436, -0.1860660],
    [0.000000, 1.388996, -0.1853580],
    [-0.017398, 1.387436, -0.186066],
    [-0.034128, 1.382814, -0.188162],
    [-0.049546, 1.375309, -0.191567],
    [-0.063060, 1.365209, -0.196148],
    [-0.074151, 1.352902, -0.201731],
    [-0.082392, 1.338861, -0.208101],
    [-0.087467, 1.323626, -0.215012],
    [-0.089180, 1.307782, -0.222199],
    [-0.087467, 1.291937, -0.229387],
    [-0.082392, 1.276702, -0.236298],
    [-0.074151, 1.262661, -0.242667],
    [-0.063060, 1.250354, -0.248250],
    [-0.049546, 1.240254, -0.252832],
    [-0.034128, 1.232749, -0.256236],
    [-0.017398, 1.228127, -0.258333],
    [0.000000, 1.176158, -0.1543360],
    [0.019472, 1.177904, -0.1535430],
    [0.038196, 1.183077, -0.1511970],
    [0.055452, 1.191476, -0.1473870],
    [0.070577, 1.202780, -0.1422590],
    [0.082989, 1.216554, -0.1360100],
    [0.092213, 1.232269, -0.1288820],
    [0.097893, 1.249320, -0.1211470],
    [0.099811, 1.267053, -0.1131030],
    [0.097893, 1.284786, -0.1050590],
    [0.092213, 1.301837, -0.0973240],
    [0.082989, 1.317552, -0.0901950],
    [0.070577, 1.331326, -0.0839470],
    [0.055452, 1.342630, -0.0788190],
    [0.038196, 1.351030, -0.0750080],
    [0.019472, 1.356202, -0.0726620],
    [0.000000, 1.357949, -0.0718700],
    [-0.019472, 1.356202, -0.072662],
    [-0.038196, 1.351030, -0.075008],
    [-0.055452, 1.342630, -0.078819],
    [-0.070577, 1.331326, -0.083947],
    [-0.082989, 1.317552, -0.090195],
    [-0.092213, 1.301837, -0.097324],
    [-0.097893, 1.284786, -0.105059],
    [-0.099811, 1.267053, -0.113103],
    [-0.097893, 1.249320, -0.121147],
    [-0.092213, 1.232269, -0.128882],
    [-0.082989, 1.216554, -0.136010],
    [-0.070577, 1.202780, -0.142259],
    [-0.055452, 1.191476, -0.147387],
    [-0.038196, 1.183077, -0.151197],
    [-0.019472, 1.177904, -0.153543],
    [0.000000, 1.160600, -0.0301800],
    [0.014535, 1.161903, -0.0295880],
    [0.028512, 1.165764, -0.0278370],
    [0.041393, 1.172034, -0.0249920],
    [0.052683, 1.180472, -0.0211650],
    [0.061949, 1.190754, -0.0165010],
    [0.068834, 1.202485, -0.0111790],
    [0.073073, 1.215213, -0.0054050],
    [0.074505, 1.228450, 0.00059900],
    [0.073073, 1.241687, 0.00660400],
    [0.068834, 1.254415, 0.01237800],
    [0.061949, 1.266145, 0.01769900],
    [0.052683, 1.276427, 0.02236300],
    [0.041393, 1.284865, 0.02619100],
    [0.028512, 1.291135, 0.02903500],
    [0.014535, 1.294996, 0.03078700],
    [0.000000, 1.296300, 0.03137800],
    [-0.014535, 1.294996, 0.0307870],
    [-0.028512, 1.291135, 0.0290350],
    [-0.041393, 1.284865, 0.0261910],
    [-0.052683, 1.276427, 0.0223630],
    [-0.061949, 1.266145, 0.0176990],
    [-0.068834, 1.254415, 0.0123780],
    [-0.073073, 1.241687, 0.0066040],
    [-0.074505, 1.228450, 0.0005990],
    [-0.073073, 1.215213, -0.005405],
    [-0.068834, 1.202485, -0.011179],
    [-0.061949, 1.190754, -0.016501],
    [-0.052683, 1.180472, -0.021165],
    [-0.041393, 1.172034, -0.024992],
    [-0.028512, 1.165764, -0.027837],
    [-0.014535, 1.161903, -0.029588],
    [0.000000, 1.154981, 0.08486900], # point 162
    [0.010408, 1.155765, 0.08552900],
    [0.020416, 1.158087, 0.08748500],
    [0.029639, 1.161858, 0.09066100],
    [0.037723, 1.166932, 0.09493500],
    [0.044358, 1.173115, 0.10014300],
    [0.049288, 1.180169, 0.10608500],
    [0.052323, 1.187824, 0.11253200],
    [0.053348, 1.195784, 0.11923700],
    [0.052323, 1.203744, 0.12594200],
    [0.049288, 1.211399, 0.13238900],
    [0.044358, 1.218453, 0.13833100],
    [0.037723, 1.224636, 0.14353900],
    [0.029639, 1.229711, 0.14781300],
    [0.020416, 1.233481, 0.15098900],
    [0.010408, 1.235803, 0.15294500],
    [0.000000, 1.236587, 0.15360500],
    [-0.010408, 1.235803, 0.1529450],
    [-0.020416, 1.233481, 0.1509890],
    [-0.029639, 1.229711, 0.1478130],
    [-0.037723, 1.224636, 0.1435390],
    [-0.044358, 1.218453, 0.1383310],
    [-0.049288, 1.211399, 0.1323890],
    [-0.052323, 1.203744, 0.1259420],
    [-0.053348, 1.195784, 0.1192370],
    [-0.052323, 1.187824, 0.1125320],
    [-0.049288, 1.180169, 0.1060850],
    [-0.044358, 1.173115, 0.1001430],
    [-0.037723, 1.166932, 0.0949350],
    [-0.029639, 1.161858, 0.0906610],
    [-0.020416, 1.158087, 0.0874850],
    [-0.010408, 1.155765, 0.0855290], # point 192

    # Ear 2

    [-0.394572, 1.668385, 0.443155],
    [-0.395946, 1.668825, 0.450134],
    [-0.398350, 1.668366, 0.456827],
    [-0.401693, 1.667025, 0.462977],
    [-0.405845, 1.664855, 0.468347],
    [-0.410648, 1.661939, 0.472731],
    [-0.415916, 1.658388, 0.475961],
    [-0.421447, 1.654340, 0.477912],
    [-0.427028, 1.649950, 0.478509],
    [-0.432446, 1.645386, 0.477730],
    [-0.437492, 1.640824, 0.475605],
    [-0.441972, 1.636439, 0.472214],
    [-0.445713, 1.632400, 0.467689],
    [-0.448573, 1.628862, 0.462203],
    [-0.450440, 1.625961, 0.455968],
    [-0.451245, 1.623808, 0.449222],
    [-0.450954, 1.622487, 0.442225],
    [-0.449580, 1.622047, 0.435246],
    [-0.447176, 1.622507, 0.428553],
    [-0.443833, 1.623847, 0.422403],
    [-0.439681, 1.626017, 0.417033],
    [-0.434879, 1.628933, 0.412648],
    [-0.429611, 1.632484, 0.409419],
    [-0.424080, 1.636532, 0.407468],
    [-0.418498, 1.640923, 0.406870],
    [-0.413080, 1.645486, 0.407649],
    [-0.408034, 1.650048, 0.409775],
    [-0.403555, 1.654433, 0.413165],
    [-0.399813, 1.658472, 0.417690],
    [-0.396954, 1.662010, 0.423176],
    [-0.395086, 1.664911, 0.429412],
    [-0.394282, 1.667064, 0.436158],
    [-0.467871, 1.701098, 0.430305],
    [-0.331122, 1.621760, 0.456585],
    [-0.333456, 1.622507, 0.468440],
    [-0.337540, 1.621727, 0.479808],
    [-0.343217, 1.619450, 0.490254],
    [-0.350270, 1.615764, 0.499376],
    [-0.358427, 1.610811, 0.506823],
    [-0.367375, 1.604780, 0.512308],
    [-0.376770, 1.597904, 0.515622],
    [-0.386251, 1.590446, 0.516637],
    [-0.395454, 1.582694, 0.515314],
    [-0.404024, 1.574945, 0.511704],
    [-0.411633, 1.567498, 0.505945],
    [-0.417988, 1.560637, 0.498258],
    [-0.422846, 1.554628, 0.488940],
    [-0.426018, 1.549700, 0.478349],
    [-0.427384, 1.546044, 0.466890],
    [-0.426890, 1.543799, 0.455005],
    [-0.424557, 1.543052, 0.443151],
    [-0.420473, 1.543832, 0.431782],
    [-0.414795, 1.546109, 0.421336],
    [-0.407743, 1.549795, 0.412215],
    [-0.399585, 1.554749, 0.404768],
    [-0.390637, 1.560780, 0.399282],
    [-0.381242, 1.567656, 0.395968],
    [-0.371761, 1.575113, 0.394953],
    [-0.362559, 1.582865, 0.396277],
    [-0.353988, 1.590614, 0.399887],
    [-0.346379, 1.598062, 0.405646],
    [-0.340024, 1.604922, 0.413332],
    [-0.335167, 1.610932, 0.422650],
    [-0.331995, 1.615859, 0.433242],
    [-0.330629, 1.619516, 0.444700],
    [-0.247091, 1.551920, 0.475392],
    [-0.250461, 1.552999, 0.492512],
    [-0.256359, 1.551872, 0.508931],
    [-0.264558, 1.548584, 0.524017],
    [-0.274744, 1.543260, 0.537191],
    [-0.286525, 1.536106, 0.547945],
    [-0.299448, 1.527397, 0.555868],
    [-0.313016, 1.517466, 0.560654],
    [-0.326709, 1.506696, 0.562120],
    [-0.340000, 1.495500, 0.560209],
    [-0.352377, 1.484309, 0.554995],
    [-0.363366, 1.473553, 0.546678],
    [-0.372545, 1.463645, 0.535577],
    [-0.379560, 1.454966, 0.522120],
    [-0.384141, 1.447849, 0.506823],
    [-0.386114, 1.442568, 0.490274],
    [-0.385401, 1.439327, 0.473110],
    [-0.382031, 1.438248, 0.455989],
    [-0.376133, 1.439375, 0.439571],
    [-0.367933, 1.442663, 0.424484],
    [-0.357748, 1.447986, 0.411311],
    [-0.345967, 1.455140, 0.400556],
    [-0.333044, 1.463850, 0.392633],
    [-0.319475, 1.473781, 0.387847],
    [-0.305783, 1.484551, 0.386381],
    [-0.292492, 1.495747, 0.388292],
    [-0.280115, 1.506938, 0.393507],
    [-0.269125, 1.517694, 0.401824],
    [-0.259947, 1.527602, 0.412925],
    [-0.252932, 1.536281, 0.426382],
    [-0.248351, 1.543398, 0.441679],
    [-0.246378, 1.548678, 0.458227],
    [-0.172957, 1.464653, 0.495215],
    [-0.176729, 1.465860, 0.514377],
    [-0.183330, 1.464599, 0.532753],
    [-0.192507, 1.460919, 0.549637],
    [-0.203907, 1.454961, 0.564381],
    [-0.217092, 1.446955, 0.576418],
    [-0.231556, 1.437207, 0.585285],
    [-0.246742, 1.426092, 0.590641],
    [-0.262066, 1.414038, 0.592282],
    [-0.276941, 1.401508, 0.590143],
    [-0.290794, 1.388983, 0.584307],
    [-0.303093, 1.376944, 0.574999],
    [-0.313366, 1.365855, 0.562575],
    [-0.321217, 1.356142, 0.547513],
    [-0.326345, 1.348177, 0.530393],
    [-0.328552, 1.342267, 0.511872],
    [-0.327755, 1.338638, 0.492661],
    [-0.323983, 1.337432, 0.473500],
    [-0.317382, 1.338692, 0.455124],
    [-0.308205, 1.342373, 0.438240],
    [-0.296805, 1.348330, 0.423496],
    [-0.283620, 1.356337, 0.411459],
    [-0.269156, 1.366085, 0.402592],
    [-0.253970, 1.377200, 0.397235],
    [-0.238646, 1.389254, 0.395595],
    [-0.223771, 1.401784, 0.397734],
    [-0.209918, 1.414309, 0.403570],
    [-0.197619, 1.426348, 0.412878],
    [-0.187346, 1.437437, 0.425302],
    [-0.179495, 1.447150, 0.440363],
    [-0.174367, 1.455115, 0.457484],
    [-0.172160, 1.461025, 0.476005],
    [-0.127609, 1.349740, 0.515095],
    [-0.130425, 1.350641, 0.529398],
    [-0.135352, 1.349700, 0.543115],
    [-0.142203, 1.346953, 0.555719],
    [-0.150712, 1.342505, 0.566725],
    [-0.160554, 1.336528, 0.575710],
    [-0.171351, 1.329252, 0.582329],
    [-0.182687, 1.320955, 0.586327],
    [-0.194126, 1.311957, 0.587552],
    [-0.205229, 1.302604, 0.585955],
    [-0.215570, 1.293254, 0.581599],
    [-0.224751, 1.284268, 0.574650],
    [-0.232419, 1.275991, 0.565377],
    [-0.238280, 1.268740, 0.554134],
    [-0.242107, 1.262794, 0.541354],
    [-0.243755, 1.258383, 0.527529],
    [-0.243160, 1.255674, 0.513189],
    [-0.240345, 1.254773, 0.498885],
    [-0.235417, 1.255715, 0.485168],
    [-0.228567, 1.258462, 0.472565],
    [-0.220057, 1.262909, 0.461559],
    [-0.210215, 1.268886, 0.452574],
    [-0.199418, 1.276162, 0.445955],
    [-0.188083, 1.284459, 0.441957],
    [-0.176643, 1.293457, 0.440732],
    [-0.165540, 1.302810, 0.442329],
    [-0.155199, 1.312160, 0.446685],
    [-0.146018, 1.321146, 0.453633],
    [-0.138350, 1.329424, 0.462907],
    [-0.132490, 1.336674, 0.474150],
    [-0.128662, 1.342620, 0.486930],
    [-0.127014, 1.347032, 0.500755],
    [-0.094056, 1.240980, 0.532795],
    [-0.095870, 1.241437, 0.543084],
    [-0.098801, 1.240206, 0.553048],
    [-0.102735, 1.237333, 0.562302],
    [-0.107522, 1.232930, 0.570492],
    [-0.112978, 1.227165, 0.577302],
    [-0.118892, 1.220261, 0.582471],
    [-0.125038, 1.212482, 0.585801],
    [-0.131180, 1.204128, 0.587162],
    [-0.137081, 1.195518, 0.586504],
    [-0.142515, 1.186986, 0.583851],
    [-0.147273, 1.178857, 0.579305],
    [-0.151171, 1.171445, 0.573041],
    [-0.154061, 1.165035, 0.565300],
    [-0.155831, 1.159872, 0.556379],
    [-0.156413, 1.156155, 0.546621],
    [-0.155785, 1.154028, 0.536401],
    [-0.153971, 1.153571, 0.526111],
    [-0.151041, 1.154803, 0.516148],
    [-0.147106, 1.157675, 0.506894],
    [-0.142319, 1.162078, 0.498704],
    [-0.136864, 1.167843, 0.491894],
    [-0.130949, 1.174747, 0.486725],
    [-0.124803, 1.182526, 0.483395],
    [-0.118662, 1.190881, 0.482034],
    [-0.112760, 1.199490, 0.482692],
    [-0.107327, 1.208022, 0.485345],
    [-0.102569, 1.216151, 0.489891],
    [-0.098670, 1.223563, 0.496154],
    [-0.095780, 1.229974, 0.503896],
    [-0.094010, 1.235136, 0.512817],
    [-0.093428, 1.238853, 0.522575] # 
    
    ], dtype=np.float32)






# Compute centroid
centroid = np.mean(vertices, axis=0).astype(np.float32)



N = len(vertices)
vertices_h = np.hstack((vertices, np.ones((N, 1), dtype=np.float32)))

# View matrix (initial translation: x=0, y=0, z=-5)
translate_x = 0.0
translate_y = 0.0
z_distance = -5.0
view = np.array([
    [1, 0, 0, translate_x],
    [0, 1, 0, translate_y],
    [0, 0, 1, z_distance],
    [0, 0, 0, 1]
], dtype=np.float32)

# Projection matrix
fov = 45.0
aspect = 800 / 600
near = 0.1
far = 100.0
fy = 1 / np.tan(fov / 2 * np.pi / 180)
fx = fy / aspect
proj = np.array([
    [fx, 0, 0, 0],
    [0, fy, 0, 0],
    [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)],
    [0, 0, -1, 0]
], dtype=np.float32)

# OpenCL setup
platforms = cl.get_platforms()
ctx = cl.Context([platforms[0].get_devices()[0]])
queue = cl.CommandQueue(ctx)
kernel_code = """
float4 mat_mul(const __global float *m, float4 v) {
    float4 res;
    res.x = m[0]*v.x + m[4]*v.y + m[8]*v.z + m[12]*v.w;
    res.y = m[1]*v.x + m[5]*v.y + m[9]*v.z + m[13]*v.w;
    res.z = m[2]*v.x + m[6]*v.y + m[10]*v.z + m[14]*v.w;
    res.w = m[3]*v.x + m[7]*v.y + m[11]*v.z + m[15]*v.w;
    return res;
}
__kernel void project(__global const float4 *vertices, __global float2 *output, __global const float *modelview, __global const float *projection) {
    int gid = get_global_id(0);
    float4 pos = vertices[gid];
    pos = mat_mul(modelview, pos);
    pos = mat_mul(projection, pos);
    if (pos.w != 0) {
        pos /= pos.w;
    }
    output[gid] = pos.xy;
}
"""
program_cl = cl.Program(ctx, kernel_code).build()  # Renamed to avoid conflict with GL program

# Buffers
input_buf = cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=vertices_h)
output_buf = cl.Buffer(ctx, cl.mem_flags.WRITE_ONLY, N * 8) # float2 size
proj_buf = cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=proj.flatten(order='F').astype(np.float32))
#edges_buf = cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=edges)

# Initial model matrix
model = np.eye(4, dtype=np.float32)

# Mouse interaction globals
left_dragging = False
wheel_dragging = False
last_x = 0.0
last_y = 0.0
angle_x = 0.0
angle_y = 0.0
need_recompute = True

# Output array
output_np = np.empty((N, 2), np.float32)
special_np = np.empty((0, 2), dtype=np.float32)  # Added for special points positions

# VBO and IBO
vbo = None
special_vbo = None  # Added for special points
ibo = None

# GL shader program
program = None  # Added

# Special points (indices)
special_indices = []

def subdivide_bezier(positions, t):
    p0 = positions[0]
    p1 = positions[1]
    p2 = positions[2]
    p3 = positions[3]
    a1 = (1 - t) * p0 + t * p1
    a2 = (1 - t) * p1 + t * p2
    a3 = (1 - t) * p2 + t * p3
    b1 = (1 - t) * a1 + t * a2
    b2 = (1 - t) * a2 + t * a3
    c1 = (1 - t) * b1 + t * b2
    left = np.array([p0, a1, b1, c1], dtype=np.float32)
    right = np.array([c1, b2, a3, p3], dtype=np.float32)
    return left, right

def compute_texture_coords(positions):
    # Change of basis matrix M3
    M3 = np.array([
        [1, 0, 0, 0],
        [-3, 3, 0, 0],
        [3, -6, 3, 0],
        [-1, 3, -3, 1]
    ], dtype=np.float32)
  
    # Inverse change of basis M^{-1}_3
    M_inv = np.array([
        [1, 0, 0, 0],
        [1, 1/3.0, 0, 0],
        [1, 2/3.0, 1/3.0, 0],
        [1, 1, 1, 1]
    ], dtype=np.float32)
  
    def compute_d(pos):
        B = np.hstack((pos, np.ones((4, 1), dtype=np.float32)))
        C = M3 @ B
        x = C[:, 0]
        y = C[:, 1]
        w = C[:, 2]
        d0 = np.linalg.det(np.array([[x[3], y[3], w[3]], [x[2], y[2], w[2]], [x[1], y[1], w[1]]]))
        d1 = -np.linalg.det(np.array([[x[3], y[3], w[3]], [x[2], y[2], w[2]], [x[0], y[0], w[0]]]))
        d2 = np.linalg.det(np.array([[x[3], y[3], w[3]], [x[1], y[1], w[1]], [x[0], y[0], w[0]]]))
        d3 = -np.linalg.det(np.array([[x[2], y[2], w[2]], [x[1], y[1], w[1]], [x[0], y[0], w[0]]]))
        return d0, d1, d2, d3
  
    d0, d1, d2, d3 = compute_d(positions)
    Delta = 3 * d2**2 - 4 * d1 * d3
  
    if abs(d1) < 1e-10:
        raise ValueError("d1 near zero, degenerate case not handled")
  
    sub_pos_list = [positions]
  
    if Delta < -1e-10:  # Loop case
        disc_inner = 4 * d1 * d3 - 3 * d2**2
        sqrt_disc = np.sqrt(disc_inner)
        t_d = d2 + sqrt_disc
        t_e = d2 - sqrt_disc
        s_d = 2 * d1
        s_e = 2 * d1
        p_d = t_d / s_d
        p_e = t_e / s_e
        splits = [p for p in [p_d, p_e] if 1e-6 < p < 1 - 1e-6]
        splits = sorted(set(splits))
        if splits:
            current_segments = [(0.0, 1.0, positions)]
            for split in splits:
                new_segments = []
                for start, end, pos in current_segments:
                    if start + 1e-6 < split < end - 1e-6:
                        t_local = (split - start) / (end - start)
                        left, right = subdivide_bezier(pos, t_local)
                        new_segments.append((start, split, left))
                        new_segments.append((split, end, right))
                    else:
                        new_segments.append((start, end, pos))
                current_segments = new_segments
            sub_pos_list = [seg[2] for seg in current_segments]
  
    tex_list = []
    for sub_pos in sub_pos_list:
        d0, d1, d2, d3 = compute_d(sub_pos)
        Delta = 3 * d2**2 - 4 * d1 * d3
        F = np.zeros((4, 4), dtype=np.float32)
        if Delta > 1e-10 or abs(Delta) < 1e-10:  # Serpentine or Cusp
            if Delta > 1e-10:
                sqrt_Delta = np.sqrt(Delta)
                offset = sqrt_Delta / np.sqrt(3)
                tl = d2 + offset
                tm = d2 - offset
            else:  # Cusp
                tl = d2
                tm = d2
            sl = 2 * d1
            sm = 2 * d1
            norm_l = np.sqrt(tl**2 + sl**2)
            if norm_l > 0:
                tl /= norm_l
                sl /= norm_l
            norm_m = np.sqrt(tm**2 + sm**2)
            if norm_m > 0:
                tm /= norm_m
                sm /= norm_m
            else:
                sm = 1.0
            F[0, 0] = tl * tm
            F[0, 1] = tl**3
            F[0, 2] = tm**3
            F[0, 3] = 1
            F[1, 0] = -sm * tl - sl * tm
            F[1, 1] = -3 * sl * tl**2
            F[1, 2] = -3 * sm * tm**2
            F[1, 3] = 0
            F[2, 0] = sl * sm
            F[2, 1] = 3 * sl**2 * tl
            F[2, 2] = 3 * sm**2 * tm
            F[2, 3] = 0
            F[3, 0] = 0
            F[3, 1] = -sl**3
            F[3, 2] = -sm**3
            F[3, 3] = 0
        else:  # Loop
            disc_inner = 4 * d1 * d3 - 3 * d2**2
            sqrt_disc = np.sqrt(disc_inner)
            t_d = d2 + sqrt_disc
            t_e = d2 - sqrt_disc
            s_d = 2 * d1
            s_e = 2 * d1
            F[0, 0] = t_d * t_e
            F[0, 1] = t_d**2 * t_e
            F[0, 2] = t_d * t_e**2
            F[0, 3] = 1
            F[1, 0] = -s_e * t_d - s_d * t_e
            F[1, 1] = -s_e * t_d**2 - 2 * s_d * t_e * t_d
            F[1, 2] = -s_d * t_e**2 - 2 * s_e * t_d * t_e
            F[1, 3] = 0
            F[2, 0] = s_d * s_e
            F[2, 1] = t_e * s_d**2 + 2 * s_e * t_d * s_d
            F[2, 2] = t_d * s_e**2 + 2 * s_d * t_e * s_e
            F[2, 3] = 0
            F[3, 0] = 0
            F[3, 1] = -s_d**2 * s_e
            F[3, 2] = -s_d * s_e**2
            F[3, 3] = 0
        tex_coords = M_inv @ F
        # Orientation test
        if Delta > 1e-10 or abs(Delta) < 1e-10:  # Serpentine or Cusp
            if d1 < 0:
                tex_coords[:, 0] *= -1
                tex_coords[:, 1] *= -1
        else:  # Loop
            p_d = t_d / s_d
            p_e = t_e / s_e
            h0 = p_d * p_e
            h1 = (1 - p_d) * (1 - p_e)
            h = h0 if abs(h0) > abs(h1) else h1
            if d1 * h > 0:
                tex_coords[:, 0] *= -1
                tex_coords[:, 1] *= -1
        tex_list.append(tex_coords)
    return list(zip(sub_pos_list, tex_list))
    

def fit_cubic_bezier(points):
    """
    Fits a cubic Bezier curve to a set of 2D points.
    The first point is P0 and the last point is P3.
    Returns the four control points of the cubic Bezier curve.
    Parameters:
        points (list or np.ndarray): List of [x, y] points.
    Returns:
        np.ndarray: Array of shape (4, 2) containing control points [P0, P1, P2, P3].
    """
    # Convert points to numpy array
    points = np.array(points, dtype=float)
    n = len(points)
    if n < 2:
        raise ValueError("At least two points are required.")
    # Extract P0 and P3
    P0 = points[0]
    P3 = points[-1]
    # Parameterize points by chord length
    distances = np.sqrt(np.sum(np.diff(points, axis=0)**2, axis=1))
    cumulative_dist = np.cumsum(np.concatenate(([0], distances)))
    t = cumulative_dist / cumulative_dist[-1]
    def bezier_curve(t, P0, P1, P2, P3):
        """Evaluate cubic Bezier curve at parameter t."""
        t = np.atleast_1d(t)[:, None]
        P0, P1, P2, P3 = np.array(P0), np.array(P1), np.array(P2), np.array(P3)
        return (1-t)**3 * P0 + 3*(1-t)**2 * t * P1 + 3*(1-t) * t**2 * P2 + t**3 * P3
    def objective(params):
        """Objective function to minimize: sum of squared distances to points."""
        P1 = params[:2]
        P2 = params[2:]
        error = 0
        for i, ti in enumerate(t):
            B = bezier_curve(ti, P0, P1, P2, P3)
            error += np.sum((B - points[i])**2)
        return error
    def constraint(params):
        """Constraint for serpentine: discriminant > 0"""
        P1 = params[:2]
        P2 = params[2:]
        c0 = P0
        c1 = 3 * (P1 - P0)
        c2 = 3 * (P2 - 2 * P1 + P0)
        c3 = P3 - 3 * P2 + 3 * P1 - P0
        def det3(a, b, c):
            return a[0] * (b[1] - c[1]) - a[1] * (b[0] - c[0]) + (b[0] * c[1] - b[1] * c[0])
        d0 = det3(c3, c2, c1)
        d1 = -det3(c3, c2, c0)
        d2 = det3(c3, c1, c0)
        d3 = -det3(c2, c1, c0)
        delta1 = d0 * d2 - d1**2
        delta2 = d1 * d2 - d0 * d3
        delta3 = d1 * d3 - d2**2
        disc = 4 * delta1 * delta3 - delta2**2
        return disc
    # Initial guess for P1 and P2 (linear interpolation between P0 and P3)
    P1_guess = points[int(n/3)] # Roughly 1/3 along the points
    P2_guess = points[int(2*n/3)] # Roughly 2/3 along the points
    initial_guess = np.concatenate([P1_guess, P2_guess])
    # Optimize to find P1 and P2 with constraint
    cons = {'type': 'ineq', 'fun': constraint}
    result = minimize(objective, initial_guess, method='SLSQP', constraints=[cons])
    if not result.success:
        raise RuntimeError("Optimization failed: " + result.message)
    P1 = result.x[:2]
    P2 = result.x[2:]
    # Return control points
    return np.array([P0, P1, P2, P3])

def rotation_matrix(ax, ay):
    ax = ax * np.pi / 180
    ay = ay * np.pi / 180
    rx = np.array([
        [1, 0, 0, 0],
        [0, np.cos(ax), -np.sin(ax), 0],
        [0, np.sin(ax), np.cos(ax), 0],
        [0, 0, 0, 1]
    ], dtype=np.float32)
    ry = np.array([
        [np.cos(ay), 0, np.sin(ay), 0],
        [0, 1, 0, 0],
        [-np.sin(ay), 0, np.cos(ay), 0],
        [0, 0, 0, 1]
    ], dtype=np.float32)
    return ry @ rx

def translation_matrix(tx, ty, tz):
    return np.array([
        [1, 0, 0, tx],
        [0, 1, 0, ty],
        [0, 0, 1, tz],
        [0, 0, 0, 1]
    ], dtype=np.float32)

def model_matrix(ax, ay):
    # Translate to origin (subtract centroid), rotate, translate back
    T_to_origin = translation_matrix(-centroid[0], -centroid[1], -centroid[2])
    R = rotation_matrix(ax, ay)
    T_back = translation_matrix(centroid[0], centroid[1], centroid[2])
    return T_back @ R @ T_to_origin

def mouse_button_callback(window, button, action, mods):
    global left_dragging, wheel_dragging, last_x, last_y
    if button == glfw.MOUSE_BUTTON_LEFT:
        if action == glfw.PRESS:
            left_dragging = True
            last_x, last_y = glfw.get_cursor_pos(window)
        else:
            left_dragging = False
    elif button == glfw.MOUSE_BUTTON_MIDDLE:
        if action == glfw.PRESS:
            wheel_dragging = True
            last_x, last_y = glfw.get_cursor_pos(window)
        else:
            wheel_dragging = False

def cursor_pos_callback(window, x, y):
    global left_dragging, wheel_dragging, last_x, last_y, angle_x, angle_y, translate_x, translate_y, need_recompute
    dx = x - last_x
    dy = y - last_y
    last_x = x
    last_y = y
    if left_dragging:
        # Rotate with left mouse
        angle_y += dx * 0.1
        angle_x += dy * 0.1
        need_recompute = True
    elif wheel_dragging:
        # Translate with middle mouse
        translate_x += dx * 0.005
        translate_y -= dy * 0.005
        # Update view matrix
        global view
        view[0, 3] = translate_x
        view[1, 3] = translate_y
        need_recompute = True

def scroll_callback(window, x_offset, y_offset):
    global z_distance, need_recompute
    # Zoom in/out by adjusting z_distance
    z_distance += y_offset * 0.5
    # Clamp to prevent camera from getting too close or too far
    z_distance = min(max(z_distance, -20.0), -2.0)
    # Update view matrix
    global view
    view[2, 3] = z_distance
    need_recompute = True

def create_shader():
    vertex_code = """
    #version 330 core
    in vec2 position;
    in vec4 texCoord;
    out vec4 vTexCoord;
   
    void main() {
        gl_Position = vec4(position, 0.0, 1.0);
        vTexCoord = texCoord;
    }
    """
    fragment_code =  """
    #version 330 core
    in vec4 vTexCoord;
    out vec4 fragColor; // Changed from gl_FragColor to fragColor
    void main() {
        float k = vTexCoord.x;
        float l = vTexCoord.y;
        float m = vTexCoord.z;
        float f = k * k * k - l * m;
        vec2 grad = vec2(dFdx(f), dFdy(f));
        float delta = length(grad);
        // Define edge as where abs(f) is within delta for anti-aliasing
        float edgeThreshold = delta * 3; // Adjusts edge thickness
        float edge = smoothstep(edgeThreshold, -edgeThreshold, abs(f));
        // Red for edge, transparent elsewhere
        vec4 edgeColor = vec4(1.0, 0.0, 0.0, edge); // Red with anti-aliased alpha
        vec4 backgroundColor = vec4(0.0, 0.0, 0.0, 0.0); // Transparent
        fragColor = mix(backgroundColor, edgeColor, edge); // Changed from gl_FragColor
    }
    """
    vertex = compileShader(vertex_code, GL_VERTEX_SHADER)
    fragment = compileShader(fragment_code, GL_FRAGMENT_SHADER)
    return compileProgram(vertex, fragment)

    """
    #version 330 core
    in vec4 vTexCoord;
    out vec4 fragColor; // Changed from gl_FragColor to fragColor
    void main() {
        
        fragColor = vec4(1.0, 0.0, 0.0, 0.0);  // Changed from gl_FragColor
    }
   
    """

# Compute texture coordinates for the cubic Bezier using Loop-Blinn method (handles serpentine, cusp, and loop)

def compute_projection():
    global model, need_recompute, output_np, special_indices, special_indices1, special_indices2 , special_np, curve_segments,  curve_segments2 ,  curve_segments3,  curve_segments4
    model = model_matrix(angle_x, angle_y)
    modelview = view @ model
    modelview_buf = cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=modelview.flatten(order='F').astype(np.float32))
    program_cl.project(queue, (N,), None, input_buf, output_buf, modelview_buf, proj_buf)
    cl.enqueue_copy(queue, output_np, output_buf)
   # print( type(output_np))
   
    special_indices = [0]
    special_indices1 = [0]
    special_indices2 = [0]
    
    # Find two points with largest distance in 2D projection for indices 162-193
    max_dist = -1.0
    max_idx1, max_idx2 = 161, 162 # Default in case no valid pair found
    for i in range(161, 192): # 193 inclusive
        for j in range(i + 1, 192):
            dist = np.sum((output_np[i] - output_np[j]) ** 2) # Squared Euclidean distance
            if dist > max_dist:
                max_dist = dist
                max_idx1, max_idx2 = i, j
    special_indices.extend([max_idx1, max_idx2])
    special_indices1.extend([max_idx1-5*32 , max_idx1-4*32 ,max_idx1-3*32 ,max_idx1-2*32, max_idx1-1*32, max_idx1])
    special_indices2.extend([max_idx2-5*32 , max_idx2-4*32 ,max_idx2-3*32 ,max_idx2-2*32, max_idx2-1*32, max_idx2])

    positions = fit_cubic_bezier(output_np[special_indices1])
    curve_segments = compute_texture_coords(positions)
    positions = fit_cubic_bezier(output_np[special_indices2])
    curve_segments2 = compute_texture_coords(positions)

    special_indices = [0]
    special_indices1 = [0]
    special_indices2 = [0]

    for i in range(354, 385): # 193 inclusive
        for j in range(i + 1, 192):
            dist = np.sum((output_np[i] - output_np[j]) ** 2) # Squared Euclidean distance
            if dist > max_dist:
                max_dist = dist
                max_idx1, max_idx2 = i, j
    special_indices.extend([max_idx1, max_idx2])

    #print(special_indices)
    special_indices1.extend([max_idx1-5*32 , max_idx1-4*32 ,max_idx1-3*32 ,max_idx1-2*32, max_idx1-1*32, max_idx1])
    special_indices2.extend([max_idx2-5*32 , max_idx2-4*32 ,max_idx2-3*32 ,max_idx2-2*32, max_idx2-1*32, max_idx2])
    #print(special_indices1)
    
    #special_np = output_np[special_indices1]  # Added: Extract positions for special points
    #print("RAW DATA fit pos",output_np[special_indices1])
    
    positions = fit_cubic_bezier(output_np[special_indices1])    
    curve_segments3 = compute_texture_coords(positions)
    positions = fit_cubic_bezier(output_np[special_indices2])
    curve_segments4 = compute_texture_coords(positions)

    need_recompute = False

    return curve_segments

def render(window):
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
   
    glUseProgram(program)  # Added: Activate shader program

  
    
    # Draw all vertices as points (white, small)
    for i, (seg_pos, seg_tex) in enumerate(curve_segments[:2]):

        glBindVertexArray(vaos[i])
        #print("pos: ", seg_pos)
        seg_indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)

        seg_pos =  np.array([
        seg_pos[0], # Point 0
        seg_pos[1],
        seg_pos[2],
        seg_pos[3]
        ], dtype=np.float32)

        
    
        glBindBuffer(GL_ARRAY_BUFFER, pos_vbos[i])
        glBufferData(GL_ARRAY_BUFFER, seg_pos.nbytes, seg_pos, GL_DYNAMIC_DRAW)
        
        pos_loc = glGetAttribLocation(program, "position")
        if pos_loc >= 0:
            glEnableVertexAttribArray(pos_loc)
            glVertexAttribPointer(pos_loc, 2, GL_FLOAT, GL_FALSE, 0, None)
        else:
            print(f"Warning: 'position' attribute not found in shader")

        glBindBuffer(GL_ARRAY_BUFFER, tex_vbos[i])
        glBufferData(GL_ARRAY_BUFFER, seg_tex.nbytes, seg_tex, GL_DYNAMIC_DRAW)
        tex_loc = glGetAttribLocation(program, "texCoord")
        if tex_loc >= 0:
            glEnableVertexAttribArray(tex_loc)
            glVertexAttribPointer(tex_loc, 4, GL_FLOAT, GL_FALSE, 0, None)
        else:
            print(f"Warning: 'texCoord' attribute not found in shader")

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebos[i])
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, seg_indices.nbytes, seg_indices, GL_DYNAMIC_DRAW)

        glDrawElements(GL_TRIANGLES, len(seg_indices), GL_UNSIGNED_INT, None)

    for i, (seg_pos, seg_tex) in enumerate(curve_segments2[:2]):

        glBindVertexArray(vaos[i])
        #print("pos: ", seg_pos)
        seg_indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)

        seg_pos =  np.array([
        seg_pos[0], # Point 0
        seg_pos[1],
        seg_pos[2],
        seg_pos[3]
        ], dtype=np.float32)

        
    
        glBindBuffer(GL_ARRAY_BUFFER, pos_vbos[i])
        glBufferData(GL_ARRAY_BUFFER, seg_pos.nbytes, seg_pos, GL_DYNAMIC_DRAW)
        
        pos_loc = glGetAttribLocation(program, "position")
        if pos_loc >= 0:
            glEnableVertexAttribArray(pos_loc)
            glVertexAttribPointer(pos_loc, 2, GL_FLOAT, GL_FALSE, 0, None)
        else:
            print(f"Warning: 'position' attribute not found in shader")

        glBindBuffer(GL_ARRAY_BUFFER, tex_vbos[i])
        glBufferData(GL_ARRAY_BUFFER, seg_tex.nbytes, seg_tex, GL_DYNAMIC_DRAW)
        tex_loc = glGetAttribLocation(program, "texCoord")
        if tex_loc >= 0:
            glEnableVertexAttribArray(tex_loc)
            glVertexAttribPointer(tex_loc, 4, GL_FLOAT, GL_FALSE, 0, None)
        else:
            print(f"Warning: 'texCoord' attribute not found in shader")

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebos[i])
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, seg_indices.nbytes, seg_indices, GL_DYNAMIC_DRAW)

        glDrawElements(GL_TRIANGLES, len(seg_indices), GL_UNSIGNED_INT, None)

    for i, (seg_pos, seg_tex) in enumerate(curve_segments3[:2]):

        glBindVertexArray(vaos[i])
        #print("pos: ", seg_pos)
        seg_indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)

        seg_pos =  np.array([
        seg_pos[0], # Point 0
        seg_pos[1],
        seg_pos[2],
        seg_pos[3]
        ], dtype=np.float32)

        
    
        glBindBuffer(GL_ARRAY_BUFFER, pos_vbos[i])
        glBufferData(GL_ARRAY_BUFFER, seg_pos.nbytes, seg_pos, GL_DYNAMIC_DRAW)
        
        pos_loc = glGetAttribLocation(program, "position")
        if pos_loc >= 0:
            glEnableVertexAttribArray(pos_loc)
            glVertexAttribPointer(pos_loc, 2, GL_FLOAT, GL_FALSE, 0, None)
        else:
            print(f"Warning: 'position' attribute not found in shader")

        glBindBuffer(GL_ARRAY_BUFFER, tex_vbos[i])
        glBufferData(GL_ARRAY_BUFFER, seg_tex.nbytes, seg_tex, GL_DYNAMIC_DRAW)
        tex_loc = glGetAttribLocation(program, "texCoord")
        if tex_loc >= 0:
            glEnableVertexAttribArray(tex_loc)
            glVertexAttribPointer(tex_loc, 4, GL_FLOAT, GL_FALSE, 0, None)
        else:
            print(f"Warning: 'texCoord' attribute not found in shader")

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebos[i])
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, seg_indices.nbytes, seg_indices, GL_DYNAMIC_DRAW)

        glDrawElements(GL_TRIANGLES, len(seg_indices), GL_UNSIGNED_INT, None)
        

    for i, (seg_pos, seg_tex) in enumerate(curve_segments4[:2]):

        glBindVertexArray(vaos[i])
        #print("pos: ", seg_pos)
        seg_indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)

        seg_pos =  np.array([
        seg_pos[0], # Point 0
        seg_pos[1],
        seg_pos[2],
        seg_pos[3]
        ], dtype=np.float32)

        
    
        glBindBuffer(GL_ARRAY_BUFFER, pos_vbos[i])
        glBufferData(GL_ARRAY_BUFFER, seg_pos.nbytes, seg_pos, GL_DYNAMIC_DRAW)
        
        pos_loc = glGetAttribLocation(program, "position")
        if pos_loc >= 0:
            glEnableVertexAttribArray(pos_loc)
            glVertexAttribPointer(pos_loc, 2, GL_FLOAT, GL_FALSE, 0, None)
        else:
            print(f"Warning: 'position' attribute not found in shader")

        glBindBuffer(GL_ARRAY_BUFFER, tex_vbos[i])
        glBufferData(GL_ARRAY_BUFFER, seg_tex.nbytes, seg_tex, GL_DYNAMIC_DRAW)
        tex_loc = glGetAttribLocation(program, "texCoord")
        if tex_loc >= 0:
            glEnableVertexAttribArray(tex_loc)
            glVertexAttribPointer(tex_loc, 4, GL_FLOAT, GL_FALSE, 0, None)
        else:
            print(f"Warning: 'texCoord' attribute not found in shader")

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebos[i])
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, seg_indices.nbytes, seg_indices, GL_DYNAMIC_DRAW)

        glDrawElements(GL_TRIANGLES, len(seg_indices), GL_UNSIGNED_INT, None)
        
       

        """
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, None)  # Modern attrib pointer
        glEnableVertexAttribArray(0)  # Enable attrib
        glPointSize(5)
        glDrawArrays(GL_POINTS, 0, 4)
        glDisableVertexAttribArray(0)  # Disable after draw
        """

    
    """
    output_np2 = output_np[:192, :]

    print(output_np2.shape)

    
    #print(output_np)
    glBindBuffer(GL_ARRAY_BUFFER, pos_vbos[0])
    glBufferData(GL_ARRAY_BUFFER,   output_np2.nbytes,   output_np2, GL_DYNAMIC_DRAW)
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, None)  # Modern attrib pointer
    glEnableVertexAttribArray(0)  # Enable attrib
    glPointSize(5)
    glDrawArrays(GL_POINTS, 0, N)
    glDisableVertexAttribArray(0)  # Disable after draw
    """
            
    glBindVertexArray(0)
    glBindBuffer(GL_ARRAY_BUFFER, 0)
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0)
   
    glUseProgram(0)  # Added: Deactivate program


# Initialize GLFW


if not glfw.init():
    raise RuntimeError("Failed to initialize GLFW")
    # Create visible window

width, height = 800, 600
window = glfw.create_window(width, height, "Bezier Curve Renderer", None, None)
if not window:
    glfw.terminate()
    raise RuntimeError("Failed to create GLFW window")
glfw.make_context_current(window)
print("OpenGL Context Version:", glGetString(GL_VERSION).decode('utf-8'))
glfw.set_mouse_button_callback(window, mouse_button_callback)
glfw.set_cursor_pos_callback(window, cursor_pos_callback)
glfw.set_scroll_callback(window, scroll_callback)
    # Enable blending




program = create_shader()


# OpenGL setup
glEnable(GL_DEPTH_TEST)
glClearColor(0, 0, 0, 1)

# Removed legacy matrix setup: glMatrixMode, glOrtho, glLoadIdentity

vaos = glGenVertexArrays(2)

pos_vbos = glGenBuffers(2)
tex_vbos = glGenBuffers(2)
ebos = glGenBuffers(2)
for i, vbo in enumerate(pos_vbos):
    glBindBuffer(GL_ARRAY_BUFFER, vbo)
    if not glIsBuffer(vbo):
        raise RuntimeError(f"Failed to generate pos_vbos[{i}] ({vbo})")
    print(f"Bound and verified pos_vbos[{i}]: {vbo}")
glBindBuffer(GL_ARRAY_BUFFER, 0)  # Unbind after checking

for i, vbo in enumerate(tex_vbos):
    glBindBuffer(GL_ARRAY_BUFFER, vbo)
    if not glIsBuffer(vbo):
        raise RuntimeError(f"Failed to generate pos_vbos[{i}] ({vbo})")
    print(f"Bound and verified tex_vbos[{i}]: {vbo}")
glBindBuffer(GL_ARRAY_BUFFER, 0)  # Unbind after checking

for i, vbo in enumerate(ebos):
    glBindBuffer(GL_ARRAY_BUFFER, vbo)
    if not glIsBuffer(vbo):
        raise RuntimeError(f"Failed to generate pos_vbos[{i}] ({vbo})")
    print(f"Bound and verified ebos_vbos[{i}]: {vbo}")
glBindBuffer(GL_ARRAY_BUFFER, 0)  # Unbind after checking

curve_segments = compute_projection()

############################### 
"""
for i, (seg_pos, seg_tex) in enumerate(curve_segments[:2]):  # Limit to 2

    seg_indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    
        
    assert seg_pos.shape[1] == 2, f"seg_pos[{i}] must be (N, 2) for 2D positions"
    assert seg_tex.shape[1] == 4, f"seg_tex[{i}] must be (N, 4) for texture coords"
  #  assert seg_indices.shape[0] == seg_pos.shape[0], f"Mismatched vertex counts in segment {i}"

        # Bind VAO
    glBindVertexArray(vaos[i])

        # Position VBO
    glBindBuffer(GL_ARRAY_BUFFER, pos_vbos[i])
    glBufferData(GL_ARRAY_BUFFER, seg_pos.nbytes, seg_pos, GL_DYNAMIC_DRAW)
    pos_loc = glGetAttribLocation(program, "position")
    if pos_loc >= 0:
        glEnableVertexAttribArray(pos_loc)
        glVertexAttribPointer(pos_loc, 2, GL_FLOAT, GL_FALSE, 0, None)
    else:
        print(f"Warning: 'position' attribute not found in shader")

        # Texture VBO
    glBindBuffer(GL_ARRAY_BUFFER, tex_vbos[i])
    glBufferData(GL_ARRAY_BUFFER, seg_tex.nbytes, seg_tex, GL_DYNAMIC_DRAW)
    tex_loc = glGetAttribLocation(program, "texCoord")
    if tex_loc >= 0:
        glEnableVertexAttribArray(tex_loc)
        glVertexAttribPointer(tex_loc, 4, GL_FLOAT, GL_FALSE, 0, None)
    else:
        print(f"Warning: 'texCoord' attribute not found in shader")

        # Element Buffer Object (EBO)
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebos[i])
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, seg_indices.nbytes, seg_indices, GL_DYNAMIC_DRAW)

        # Store metadata
    #index_counts[i] = len(seg_indices)
    #buffer_sizes[i] = (seg_pos.nbytes, seg_tex.nbytes, seg_indices.nbytes)

    # Unbind to avoid accidental state changes
glBindVertexArray(0)
glBindBuffer(GL_ARRAY_BUFFER, 0)
glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0)
    
"""
###############################


 
#vaos, pos_vbos, tex_vbos, ebos, index_counts, buffer_sizes = initialize_buffers(curve_segments, program)

while not glfw.window_should_close(window):
    glfw.poll_events()
   
    if need_recompute:
        compute_projection()
   
    render(window)
   
    glfw.swap_buffers(window)
glfw.terminate()
