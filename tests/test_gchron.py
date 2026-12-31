"""
Tests for gchron module
"""
import numpy as np
import matplotlib.pyplot as plt

from geoscripts import gchron

def test_wetherill():
    """Test wetherill function"""

    # Test ratios at 0 Ma and 1000 Ma
    r75,r68 = gchron.wetherill([0,1000])
    assert np.allclose(r75,[0,1.6774],atol=1e-4)
    assert np.allclose(r68,[0,0.1678],atol=1e-4)

def test_tera_wasserburg():
    """Test tera_wasserburg function"""

    # Test ratios at 1000 Ma
    r86,r76 = gchron.tera_wasserburg(1000)
    assert np.isclose(r86,5.959,atol=1e-3)
    assert np.isclose(r76,0.07253,atol=1e-5)

def test_add_ellipse():
    """Test add_ellipse function"""

    x,y,sx,sy = 10,5,2,0.5
    theta = np.linspace(0,2*np.pi,100)
    circle = np.c_[np.cos(theta),np.sin(theta)]

    fig,ax = plt.subplots(1)
    for rho in [0,0.8,-0.8]:
        gchron.add_ellipse(ax,x,y,sx,sy,rho,facecolor='red')
        ellipse = ax.patches[-1]

        # Test every point on the outline is at distance 1 from the center,
        # using the covariance matrix built from the 2 sigma errors
        d = ellipse.get_patch_transform().transform(circle)-[x,y]
        cov = np.array([[sx**2,rho*sx*sy],[rho*sx*sy,sy**2]])
        dist = np.einsum('ij,jk,ik->i',d,np.linalg.inv(cov),d)
        assert np.allclose(dist,1)

        # Test keyword arguments are passed on
        assert ellipse.get_facecolor()==(1,0,0,1)

    assert len(ax.patches)==3

    plt.close('all')

def test_plot_concordia():
    """Test plot_concordia function"""

    for curve in [gchron.wetherill,gchron.tera_wasserburg]:
        fig,ax = plt.subplots(1)
        gchron.plot_concordia(ax,curve,100,2000,ticks=[500,1000])

        # Test curve has the correct endpoints
        assert len(ax.lines)==3
        x,y = ax.lines[0].get_data()
        assert np.allclose((x[0],y[0]),curve(100))
        assert np.allclose((x[-1],y[-1]),curve(2000))

        # Test ticks are at the correct ages
        for line,t in zip(ax.lines[1:],[500,1000]):
            assert np.allclose(np.ravel(line.get_data()),curve(t))

        # Test ticks are not labeled by default
        assert len(ax.texts)==0

        # Test default labels
        fig2,ax2 = plt.subplots(1)
        gchron.plot_concordia(ax2,curve,0,2000,ticks=[500,1000],
                              annotate_ticks=True)
        assert [t.get_text() for t in ax2.texts]==['500 Ma','1000 Ma']
        assert np.allclose(ax2.texts[0].xy,curve(500))

        # Test default placement is below right of ticks for Wetherill and
        # above right for Tera-Wasserburg
        expected = 'top' if curve is gchron.wetherill else 'bottom'
        assert ax2.texts[0].get_ha()=='left'
        assert ax2.texts[0].get_va()==expected

        # Test modified labels, including an alias of a default (ha)
        fig3,ax3 = plt.subplots(1)
        gchron.plot_concordia(ax3,curve,100,2000,ticks=[500],
                              annotate_ticks=True,tick_fmt='{:.1f}',
                              annotate_kw={'ha':'center','fontsize':6,
                                           'xytext':(0,10)})
        label = ax3.texts[0]
        assert label.get_text()=='500.0'
        assert label.get_ha()=='center'
        assert label.get_fontsize()==6
        assert label.xyann==(0,10)

    plt.close('all')
