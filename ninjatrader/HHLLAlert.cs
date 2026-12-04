#region Using declarations
using System;
using System.ComponentModel;
using System.ComponentModel.DataAnnotations;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Threading;
using NinjaTrader.Cbi;
using NinjaTrader.Data;
using NinjaTrader.NinjaScript.DrawingTools;
#endregion

// =====================================================================
// HHLLAlert - pops up a window (plus a sound) when the swing labels line up:
//
//   BOTH HH : 3020 latest label is HH  AND  1510 latest label is HH
//   BOTH LL : 3020 latest label is LL  AND  1510 latest label is LL
//
// Put it on the 1510 UniRenko chart (T1 R15 O10). The 3020 (T1 R30 O20) is
// added as a second data series, so no second chart is needed. The labels
// come from mdAutoFibsObf with the "MD Trend" template settings, the same
// way HHLLMidband reads them (HHLLAutoFibs helper lives in HHLLMidband.cs).
//
// It alerts once when the alignment STARTS (not on every brick while it
// lasts), only in real time, and it never places or changes orders.
// Calculates once per closed brick to keep the chart light.
// =====================================================================
namespace NinjaTrader.NinjaScript.Indicators
{
	public class HHLLAlert : Indicator
	{
		private mdAutoFibsObf swings1510;
		private mdAutoFibsObf swings3020;
		private int lastState;				// +1 both HH, -1 both LL, 0 neither
		private DateTime lastAlertTime = DateTime.MinValue;
		private int lastAlertDir;

		protected override void OnStateChange()
		{
			if (State == State.SetDefaults)
			{
				Name					= "HHLLAlert";
				Description				= "Popup + sound when the 3020 and 1510 are both HH, or both LL.";
				Calculate				= Calculate.OnBarClose;
				IsOverlay				= true;
				DisplayInDataBox		= false;
				PaintPriceMarkers		= false;
				IsSuspendedWhileInactive = false;	// keep alerting when the chart tab is hidden

				Renko3020TypeId		= 2018;		// UniRenko id used by the workspace charts
				Renko3020Trend		= 1;
				Renko3020Reversal	= 30;
				Renko3020Offset		= 20;
				SwingCalcSize		= 10;
				SwingDtbStrength	= 1;
				SwingSpan			= 3;
				SwingLookback		= 200;
				AlertOnHH			= true;
				AlertOnLL			= true;
				PlaySoundAlert		= true;
				AutoCloseSeconds	= 0;
				MinSecondsBetween	= 60;
			}
			else if (State == State.Configure)
			{
				// avoid the cost of OnPriceChange on fast MNQ ticks
				Calculate = Calculate.OnBarClose;
				BarsPeriod bp = new BarsPeriod();
				bp.BarsPeriodType		= (BarsPeriodType)Renko3020TypeId;
				bp.Value				= Renko3020Trend;
				bp.Value2				= Renko3020Reversal;
				bp.BaseBarsPeriodType	= BarsPeriodType.Minute;
				bp.BaseBarsPeriodValue	= Renko3020Offset;
				AddDataSeries(bp);
			}
			else if (State == State.DataLoaded)
			{
				swings1510 = HHLLAutoFibs(BarsArray[0], SwingCalcSize, SwingDtbStrength, SwingSpan);
				swings3020 = HHLLAutoFibs(BarsArray[1], SwingCalcSize, SwingDtbStrength, SwingSpan);
			}
			else if (State == State.Realtime)
			{
				Print(string.Format("HHLLAlert {0}: live, current state {1}", Instrument.FullName,
					lastState > 0 ? "BOTH HH" : lastState < 0 ? "BOTH LL" : "not aligned"));
			}
		}

		protected override void OnBarUpdate()
		{
			if (CurrentBars[0] < 20 || CurrentBars[1] < 5)
				return;

			swings1510.Update();
			swings3020.Update();

			string l1510 = Label(swings1510, CurrentBars[0]);
			string l3020 = Label(swings3020, CurrentBars[1]);
			int state = l1510 == "HH" && l3020 == "HH" ? 1 : l1510 == "LL" && l3020 == "LL" ? -1 : 0;

			if (state != 0 && state != lastState && State == State.Realtime)
			{
				bool wanted = state > 0 ? AlertOnHH : AlertOnLL;
				// a developing swing can repaint the label off and back on;
				// don't repeat the same direction within MinSecondsBetween
				bool tooSoon = state == lastAlertDir
					&& (DateTime.Now - lastAlertTime).TotalSeconds < MinSecondsBetween;
				if (wanted && !tooSoon)
				{
					lastAlertDir = state;
					lastAlertTime = DateTime.Now;
					Fire(state > 0);
				}
			}
			lastState = state;
		}

		// Most recent label on a swing series: HH/HL/LL/LH/DT/DB or null
		private string Label(mdAutoFibsObf s, int barsAvailable)
		{
			string lowName, highName;
			int lowAgo, highAgo;
			Latest(out lowName, out lowAgo, barsAvailable, s.HigherLow, "HL", s.LowerLow, "LL", s.DoubleBottom, "DB");
			Latest(out highName, out highAgo, barsAvailable, s.LowerHigh, "LH", s.HigherHigh, "HH", s.DoubleTop, "DT");
			if (lowAgo < 0) return highName;
			if (highAgo < 0) return lowName;
			if (lowAgo == highAgo) return null;
			return lowAgo < highAgo ? lowName : highName;
		}

		private void Latest(out string name, out int ago, int barsAvailable,
			Series<double> a, string aName, Series<double> b, string bName, Series<double> c, string cName)
		{
			name = null;
			ago = -1;
			int ia = LatestAgo(a, barsAvailable), ib = LatestAgo(b, barsAvailable), ic = LatestAgo(c, barsAvailable);
			if (ia >= 0) { name = aName; ago = ia; }
			if (ib >= 0 && (ago < 0 || ib < ago)) { name = bName; ago = ib; }
			if (ic >= 0 && (ago < 0 || ic < ago)) { name = cName; ago = ic; }
		}

		private int LatestAgo(Series<double> s, int barsAvailable)
		{
			int max = Math.Min(SwingLookback, barsAvailable);
			for (int i = 0; i <= max; i++)
				if (s.IsValidDataPoint(i) && s[i] != 0)
					return i;
			return -1;
		}

		private void Fire(bool hh)
		{
			string what = hh ? "3020 HH  +  1510 HH" : "3020 LL  +  1510 LL";
			string inst = Instrument.MasterInstrument.Name;
			string when = DateTime.Now.ToString("HH:mm:ss");
			double price = Close[0];
			Print(string.Format("HHLLAlert {0} {1}: {2} @ {3}", inst, when, what, price));

			Draw.Text(this, "HHLLA_" + CurrentBar, hh ? "HH/HH" : "LL/LL", 0,
				hh ? High[0] + 6 * TickSize : Low[0] - 6 * TickSize, hh ? Brushes.Lime : Brushes.Magenta);

			if (PlaySoundAlert)
			{
				try { PlaySound(Path.Combine(NinjaTrader.Core.Globals.InstallDir, "sounds", "Alert2.wav")); }
				catch { }
			}

			// BeginInvoke = asynchronous: the indicator thread never waits on
			// the UI thread (no deadlock risk)
			Application app = Application.Current;
			if (app == null)
				return;
			int autoClose = AutoCloseSeconds;
			app.Dispatcher.BeginInvoke(new Action(() => ShowPopup(hh, inst, what, when, price, autoClose)));
		}

		// UI thread
		private static void ShowPopup(bool hh, string inst, string what, string when, double price, int autoClose)
		{
			try
			{
				Brush back = new SolidColorBrush(hh ? Color.FromRgb(0, 110, 0) : Color.FromRgb(150, 0, 110));
				StackPanel panel = new StackPanel { Margin = new Thickness(24, 18, 24, 18) };
				panel.Children.Add(new TextBlock
				{
					Text = inst + (hh ? "  BOTH HH" : "  BOTH LL"),
					FontSize = 30, FontWeight = FontWeights.Bold, Foreground = Brushes.White,
					HorizontalAlignment = HorizontalAlignment.Center
				});
				panel.Children.Add(new TextBlock
				{
					Text = what, FontSize = 18, Foreground = Brushes.White,
					HorizontalAlignment = HorizontalAlignment.Center, Margin = new Thickness(0, 8, 0, 0)
				});
				panel.Children.Add(new TextBlock
				{
					Text = when + "   price " + price, FontSize = 14, Foreground = Brushes.White,
					HorizontalAlignment = HorizontalAlignment.Center, Margin = new Thickness(0, 6, 0, 12)
				});
				Button ok = new Button { Content = "OK", Width = 90, Height = 30, FontSize = 14 };
				panel.Children.Add(ok);

				Window w = new Window
				{
					Title = "HHLLAlert - " + inst,
					Content = panel,
					Background = back,
					SizeToContent = SizeToContent.WidthAndHeight,
					WindowStartupLocation = WindowStartupLocation.CenterScreen,
					Topmost = true,
					ShowInTaskbar = true,
					ResizeMode = ResizeMode.NoResize
				};
				ok.Click += (s, e) => w.Close();
				w.Show();
				w.Activate();

				if (autoClose > 0)
				{
					DispatcherTimer t = new DispatcherTimer { Interval = TimeSpan.FromSeconds(autoClose) };
					t.Tick += (s, e) => { t.Stop(); if (w.IsVisible) w.Close(); };
					t.Start();
				}
			}
			catch (Exception ex)
			{
				NinjaTrader.Code.Output.Process("HHLLAlert popup failed - " + ex.Message, PrintTo.OutputTab1);
			}
		}

		#region Properties
		[NinjaScriptProperty]
		[Display(Name = "Alert on both HH", GroupName = "1. Alerts", Order = 1)]
		public bool AlertOnHH { get; set; }

		[NinjaScriptProperty]
		[Display(Name = "Alert on both LL", GroupName = "1. Alerts", Order = 2)]
		public bool AlertOnLL { get; set; }

		[NinjaScriptProperty]
		[Display(Name = "Play sound", GroupName = "1. Alerts", Order = 3)]
		public bool PlaySoundAlert { get; set; }

		[NinjaScriptProperty]
		[Range(0, 3600)]
		[Display(Name = "Auto-close popup (seconds, 0 = stay)", GroupName = "1. Alerts", Order = 4)]
		public int AutoCloseSeconds { get; set; }

		[NinjaScriptProperty]
		[Range(0, 3600)]
		[Display(Name = "Min seconds between same alert", GroupName = "1. Alerts", Order = 5)]
		public int MinSecondsBetween { get; set; }

		[NinjaScriptProperty]
		[Display(Name = "3020 bars type id (UniRenko)", GroupName = "2. 3020 series", Order = 1)]
		public int Renko3020TypeId { get; set; }

		[NinjaScriptProperty]
		[Range(1, int.MaxValue)]
		[Display(Name = "3020 trend", GroupName = "2. 3020 series", Order = 2)]
		public int Renko3020Trend { get; set; }

		[NinjaScriptProperty]
		[Range(1, int.MaxValue)]
		[Display(Name = "3020 reversal", GroupName = "2. 3020 series", Order = 3)]
		public int Renko3020Reversal { get; set; }

		[NinjaScriptProperty]
		[Range(1, int.MaxValue)]
		[Display(Name = "3020 offset", GroupName = "2. 3020 series", Order = 4)]
		public int Renko3020Offset { get; set; }

		[NinjaScriptProperty]
		[Range(1, int.MaxValue)]
		[Display(Name = "Swing calc size", GroupName = "3. Swings (MD Trend template)", Order = 1)]
		public int SwingCalcSize { get; set; }

		[NinjaScriptProperty]
		[Range(0, int.MaxValue)]
		[Display(Name = "Swing DT/DB strength", GroupName = "3. Swings (MD Trend template)", Order = 2)]
		public int SwingDtbStrength { get; set; }

		[NinjaScriptProperty]
		[Range(1, int.MaxValue)]
		[Display(Name = "Swing span", GroupName = "3. Swings (MD Trend template)", Order = 3)]
		public int SwingSpan { get; set; }

		[NinjaScriptProperty]
		[Range(10, 5000)]
		[Display(Name = "Swing lookback (bars)", GroupName = "3. Swings (MD Trend template)", Order = 4)]
		public int SwingLookback { get; set; }
		#endregion
	}
}
