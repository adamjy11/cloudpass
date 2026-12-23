"""Build the 50–84% slice of the mountain journey using Blender 5.2 in background mode."""
from pathlib import Path
import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'
scene.unit_settings.scale_length = 1
bpy.context.preferences.filepaths.save_version = 0
rng = np.random.default_rng(734)
table = rng.uniform(-1, 1, (256,256))

def noise(x, y):
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    a, b = x-i, y-j
    a, b = a*a*(3-2*a), b*b*(3-2*b)
    def sample(u,v):
        return table[(i+u)%256,(j+v)%256]
    return (1-b)*((1-a)*sample(0,0)+a*sample(1,0))+b*((1-a)*sample(0,1)+a*sample(1,1))

def crags(x,y,size):
    # Rotate octave axes so cliff details don't follow the grid.
    u,v = x/size,y/size
    value = 0
    for i in range(7):
        value += (.42-abs(noise(u+17*i,v)))*(.51**i)
        u,v = 1.71*u+1.22*v, 1.71*v-1.22*u
    return value

def ridge(x,y,points,fall):
    h = -1e5
    for (u,v,a),(w,z,b) in zip(points,points[1:]):
        t = np.clip(((x-u)*(w-u)+(y-v)*(z-v))/((w-u)**2+(z-v)**2),0,1)
        h = np.maximum(h,a+(b-a)*t-fall*np.hypot(x-u-t*(w-u),y-v-t*(z-v)))
    return h

def terrain(name,material,xs,ys,heights):
    x,y = np.meshgrid(xs,ys)
    h = heights(x,y)
    # Signed clearance of the western horizon at the low sun angle, not a baked light colour.
    horizon = np.maximum.accumulate(h+.32*x,axis=1)-.32*x
    visibility = np.clip(1-(horizon-h)/9,0,1)
    # Local u,v run across the summit and toward camera. Rotate into the shot's world frame.
    co = np.stack((.91*x+.414608*y,1200+.414608*x-.91*y,h),axis=-1).reshape(-1,3)
    n,m = h.shape
    k = np.arange(n*m).reshape(n,m)[:-1,:-1].ravel()
    faces = np.stack((k,k+m,k+m+1,k+1),axis=-1)
    assert np.isfinite(co).all() and np.all(np.diff(xs)>0) and np.all(np.diff(ys)>0)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(co.tolist(),[],faces.tolist())
    assert not mesh.validate()
    mesh.update()
    mesh.polygons.foreach_set('use_smooth',np.ones(len(faces),dtype=bool))
    uv = mesh.uv_layers.new(name='UVMap')
    coords = np.stack(((x-xs[0])/np.ptp(xs),(y-ys[0])/np.ptp(ys)),axis=-1).reshape(-1,2)
    uv.data.foreach_set('uv',coords[faces.ravel()].astype('f').ravel())
    attr = mesh.color_attributes.new(name='Horizon',type='BYTE_COLOR',domain='POINT')
    tint = np.stack((visibility,visibility,visibility,np.ones_like(h)),axis=-1)
    attr.data.foreach_set('color',tint.astype('f').ravel())
    obj=bpy.data.objects.new(name,mesh)
    scene.collection.objects.link(obj)
    mat=bpy.data.materials.new(material)
    mat.use_nodes=True
    node=next(n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
    node.inputs['Base Color'].default_value=(.68,.76,.85,1)
    node.inputs['Roughness'].default_value=.84
    mesh.materials.append(mat)
    print(name,len(faces)*2,'tris',float(h.min()),float(h.max()))
    return obj

def summit(x,y):
    r=np.hypot(x,y)
    amp=np.clip(r/230,0.04,1)
    u=x+amp*(42*noise(x/175,y/224)+11*noise(x/42,y/61))
    v=y+amp*48*noise(x/190+4,y/215)
    chain=[(-2350,150,1120),(-1430,-180,1600),(-1120,-50,1700),(-889,-85,1620),
           (-715,-170,1890),(-638,-121,1860),(-382,-96,2140),(-272,-75,2020),
           (-104,-55,2230),(-70,-30,2220),(0,0,2300),(145,-67,2135),(215,-44,2119),
           (520,18,1820),(690,10,1765),(825,-120,1880),(1250,155,1510),(2300,-40,1100)]
    main=ridge(u,v,chain,1.26)
    for line in [[(0,0,2300),(-67,226,2105),(-215,432,1900),(-246,509,1885),(-575,980,1350)],
                 [(-382,-96,2140),(-519,168,1900),(-832,524,1620),(-1060,768,1300)],
                 [(0,0,2300),(235,235,1980),(328,388,1860),(540,615,1580),(843,1180,1080)],
                 [(825,-120,1880),(695,350,1570),(800,660,1410)]]:
        main=np.maximum(main,ridge(u,v,line,1.45))
    floor=1040-.13*np.abs(y)+90*noise(x/400,y/300)
    detail=crags(u+.29*v,v*.61,145)*95+crags(u-.4*v,v*.57,52)*27
    return np.maximum(0,np.maximum(main,floor)+amp*detail)

def passHeight(x,y):
    h=ridge(x,y,[(-1860,1660,1760),(-995,1960,1430),(-710,2010,1216),(-575,1990,1169),
                 (-452,2010,1190),(-225,1942,1105),(102,1875,1270),(451,1750,1355),(1350,1810,1490)],1.03)
    return np.maximum(0,h+crags(x,y*.85,80)*49+crags(x+.48*y,y,21)*13)

def far(x,y):
    h=1290+320*crags(x,y,850)+120*crags(x,y,230)
    for i in range(45):
        u,v=rng.uniform(-8200,8200),rng.uniform(-7000,-900)
        peak=rng.uniform(1630,2270)
        if abs(u)<1250: peak-=420
        h=np.maximum(h,peak-.62*np.hypot(x-u,(y-v)*1.4)+crags(x,y,238)*95)
    return np.maximum(0,h-1.8*np.maximum(0,y+850))

def axis(extent,count):
    t=np.linspace(-1,1,count)
    return extent*(.41*t+.59*t**3)

terrain('SM_MainPeak','M_SummitSnow',axis(2530,409),axis(1580,241),summit)
terrain('SM_WindPass','M_WindSlab',axis(1750,213)-375,np.linspace(1200,2490,114),passHeight)
terrain('SM_FarRange_A','M_DistantSnow',np.linspace(-9500,9500,281),np.linspace(-8200,300,97),far)
poi=bpy.data.objects.new('POI_Summit',None)
scene.collection.objects.link(poi)
poi.location=(0,1200,2300)
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type=='VIEW_3D':
            space=area.spaces.active
            space.clip_end=50000
            space.region_3d.view_distance=5200
            space.region_3d.view_location=(0,950,1480)
bpy.ops.wm.save_as_mainfile(filepath=str(ROOT/'blender/scenes/snow_mountain.blend'),compress=True)
out=ROOT/'public/models/snow_mountain.glb'
bpy.ops.export_scene.gltf(filepath=str(out),export_format='GLB',export_yup=True,export_vertex_color='ACTIVE',export_animations=False)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(out))
for o in bpy.context.scene.objects:
    if o.type=='MESH':
        assert len(o.data.color_attributes) and len(o.data.uv_layers) and abs(o.scale.x-1)<1e-5
        print('roundtrip',o.name,len(o.data.polygons),tuple(o.dimensions))
