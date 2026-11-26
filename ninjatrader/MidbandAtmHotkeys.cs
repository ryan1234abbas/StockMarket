#region Using declarations
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.ComponentModel.DataAnnotations;
using System.IO;
using System.Threading.Tasks;
using System.Windows.Input;
using System.Windows.Media;
using NinjaTrader.Cbi;
using NinjaTrader.Gui.Chart;
using NinjaTrader.NinjaScript.DrawingTools;
#endregion

// MidbandAtmHotkeys - chart hotkeys that place a LIMIT entry next to the
// MD midband (mdTBandObf) and hand it to the ATM strategy currently selected
// in Chart Trader (same account and quantity as Chart Trader):
//
//   Shift+B   buy limit  @ midband + 2 ticks
//   Shift+S   sell limit @ midband - 2 ticks
//   Shift+X   cancel the working entry limits placed by these keys
//
// While the entry is working it FOLLOWS the midband: on every closed brick it is
// moved to midband +/- 2 ticks. Following stops when the entry fills (the ATM
// then manages stop/target), is cancelled, or is dragged by hand on the chart.
// The midband is the green line (MidlineUp) while the band is green and the
// magenta line (MidlineDn) while it is magenta.
//
// Background exit (CloseOnBackgroundFlip): when this chart's MD background
// (mdBackgroundObf) turns red/magenta, every BUY placed by these keys is closed
// (its ATM is closed: position flattened, stop/target and any unfilled entry
// cancelled); when it turns green, every SELL is closed.
//
// Add it to the 1510 chart as an indicator, open Chart Trader, pick an ATM
// strategy, click the chart, then press the keys. One working entry per side.
// A buy limit above the market (or sell limit below) fills right away.
namespace NinjaTrader.NinjaScript.Indicators
{
	public class MidbandAtmHotkeys : Indicator
	{
		private mdTBandObf band;
		private mdBackgroundObf background;
		private int lastTrend;		// +1 green, -1 red, 0 unknown
		private readonly object sync = new object();
		private double mid;			// last midband value (0 = none)
		private Order buyOrder, sellOrder;	// working entries that follow the midband
		private double buyLast, buyPrev, sellLast, sellPrev;	// prices we set (drag detection)
		// every ATM started by the keys, until it is done (closed on a background flip)
		private readonly List<NinjaTrader.NinjaScript.AtmStrategy> buyAtms = new List<NinjaTrader.NinjaScript.AtmStrategy>();
		private readonly List<NinjaTrader.NinjaScript.AtmStrategy> sellAtms = new List<NinjaTrader.NinjaScript.AtmStrategy>();
		private bool keysHooked;
		private StreamWriter logFile;

		protected override void OnStateChange()
		{
			if (State == State.SetDefaults)
			{
				Name						= "MidbandAtmHotkeys";
				Description					= "Shift+B / Shift+S: limit entry at midband +/- ticks using the Chart Trader ATM; the order follows the midband until filled; closes on an opposite background flip.";
				Calculate					= Calculate.OnBarClose;
				IsOverlay					= true;
				DisplayInDataBox			= false;
				PaintPriceMarkers			= false;
				IsSuspendedWhileInactive	= false;
				OffsetTicks				= 2;
				CloseOnBackgroundFlip	= true;
				UseClosedBarBackground	= true;
				MidbandPeriod			= 55;
				MidbandOffset			= 3.5;
				BgLength				= 20;
				BgTrigAvg				= 5;
				BgLength2				= 80;
				BgTrigAvg2				= 20;
				BgPeriod				= 55;
				BgOffsetMultiplier		= 3.5;
			}
			else if (State == State.Configure)
			{
				// once per closed brick: on every price change the two hosted MD
				// indicators made the MNQ UniRenko charts fall ~20 min behind
				// (11/25 09:25). Forced here so copies saved on a chart with
				// OnPriceChange are switched too.
				Calculate = Calculate.OnBarClose;
			}
			else if (State == State.DataLoaded)
			{
				band = MAHTBand(Input, MidbandPeriod, MidbandOffset);
				background = MAHBackground(Input, BgLength, BgTrigAvg, BgLength2, BgTrigAvg2, BgPeriod, BgOffsetMultiplier);
				try
				{
					string path = Path.Combine(NinjaTrader.Core.Globals.UserDataDir, "MidbandAtmHotkeys.log");
					logFile = new StreamWriter(path, true) { AutoFlush = true };
				}
				catch (Exception e)
				{
					Print("MidbandAtmHotkeys: could not open log file - " + e.Message);
				}
			}
			else if (State == State.Historical)
			{
				if (ChartControl != null && !keysHooked)
				{
					keysHooked = true;
					ChartControl.Dispatcher.InvokeAsync(() => ChartControl.PreviewKeyDown += OnChartKeyDown);
				}
			}
			else if (State == State.Realtime)
			{
				ShowStatus();
			}
			else if (State == State.Terminated)
			{
				if (keysHooked && ChartControl != null)
				{
					keysHooked = false;
					ChartControl.Dispatcher.InvokeAsync(() => ChartControl.PreviewKeyDown -= OnChartKeyDown);
				}
				bool had;
				lock (sync)
				{
					had = buyOrder != null || sellOrder != null || buyAtms.Count > 0 || sellAtms.Count > 0;
					buyOrder = sellOrder = null;
					buyAtms.Clear();
					sellAtms.Clear();
				}
				if (had)
					Log2("removed - its orders/trades stay open, no longer follow the midband or close on a flip");
				lock (logLock)
					if (logFile != null)
					{
						logFile.Dispose();
						logFile = null;
					}
			}
		}

		private readonly object logLock = new object();

		// any thread
		private void Log2(string msg)
		{
			string line = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss") + " " + msg;
			Print("MidbandAtmHotkeys: " + line);
			lock (logLock)
				try { if (logFile != null) logFile.WriteLine(line); } catch { }
		}

		// log from a worker thread, then redraw the label on the indicator thread
		// (no lock may be held when this is called)
		private void Notify(string msg)
		{
			Log2(msg);
			try { TriggerCustomEvent(o => ShowStatus(), null); } catch { }
		}

		protected override void OnBarUpdate()
		{
			if (CurrentBar < 1)
				return;
			background.Update();

			double m = 0;
			if (band.MidlineUp.IsValidDataPoint(0) && band.MidlineUp[0] > 0)
				m = band.MidlineUp[0];
			else if (band.MidlineDn.IsValidDataPoint(0) && band.MidlineDn[0] > 0)
				m = band.MidlineDn[0];

			bool changed = false;
			lock (sync)
			{
				mid = m;
				if (State == State.Realtime)
				{
					changed |= DropFinished(buyAtms);
					changed |= DropFinished(sellAtms);
				}
			}
			// orders are moved with no lock held (see THREADING)
			if (State == State.Realtime && m > 0)
			{
				changed |= Follow(true, m);
				changed |= Follow(false, m);
			}

			string rgb;
			// on bar close [0] already is the closed brick the chart has painted
			int trend = BackgroundTrend(UseClosedBarBackground && Calculate != Calculate.OnBarClose ? 1 : 0, out rgb);
			if (trend != 0 && trend != lastTrend)
			{
				int previous = lastTrend;
				lastTrend = trend;
				// the first known color is a baseline, not a flip
				if (State == State.Realtime && previous != 0)
				{
					Log2(string.Format("BACKGROUND {0} -> {1} ({2}) close={3}", previous > 0 ? "GREEN" : "RED",
						trend > 0 ? "GREEN" : "RED", rgb, Close[0]));
					if (CloseOnBackgroundFlip)
						changed |= CloseSide(trend < 0);	// red closes buys, green closes sells
				}
			}

			if (changed)
				ShowStatus();
		}

		// close every ATM of one side (position + its orders, incl. an unfilled entry)
		private bool CloseSide(bool buys)
		{
			List<NinjaTrader.NinjaScript.AtmStrategy> atms;
			lock (sync)
			{
				DropFinished(buys ? buyAtms : sellAtms);
				atms = new List<NinjaTrader.NinjaScript.AtmStrategy>(buys ? buyAtms : sellAtms);
				(buys ? buyAtms : sellAtms).Clear();
				if (buys) buyOrder = null; else sellOrder = null;
			}
			foreach (NinjaTrader.NinjaScript.AtmStrategy atm in atms)
			{
				try
				{
					atm.CloseStrategy("MidbandAtmHotkeys");
					Log2(string.Format("CLOSE {0} - background turned {1} (ATM {2})", buys ? "BUY" : "SELL",
						buys ? "RED" : "GREEN", atm.DisplayName));
				}
				catch (Exception e)
				{
					Log2("close failed - " + e.Message + " - CLOSE IT BY HAND");
				}
			}
			return atms.Count > 0;
		}

		// forget ATMs that are finished (stopped/targeted out or closed by hand). Under sync.
		private bool DropFinished(List<NinjaTrader.NinjaScript.AtmStrategy> atms)
		{
			return atms.RemoveAll(a => a == null || a.State == State.Terminated) > 0;
		}

		// +1 green, -1 red, 0 unknown - the brush mdBackgroundObf paints
		// behind the bar, matched to the nearer of its bull/bear colors
		private int BackgroundTrend(int ago, out string rgb)
		{
			rgb = "none";
			if (ago > CurrentBar)
				return 0;
			Brush b = background.BackBrushes[ago];
			if (b == null)
				b = background.BackBrushesAll[ago];
			SolidColorBrush sb = b as SolidColorBrush;
			if (sb == null)
				return 0;
			Color c = sb.Color;
			rgb = string.Format("#{0:X2}{1:X2}{2:X2}", c.R, c.G, c.B);
			int dBull = ColorDist(c, background.BullColor);
			int dBear = ColorDist(c, background.BearColor);
			if (dBull < 0 || dBear < 0 || dBull == dBear)
				return 0;
			return dBull < dBear ? 1 : -1;
		}

		private static int ColorDist(Color c, Brush reference)
		{
			SolidColorBrush r = reference as SolidColorBrush;
			if (r == null)
				return -1;
			int dr = c.R - r.Color.R, dg = c.G - r.Color.G, db = c.B - r.Color.B;
			return dr * dr + dg * dg + db * db;
		}

		// move a working entry to midband +/- offset; returns true when its
		// status changed (moved, filled, cancelled, dragged). Indicator thread,
		// called with NO lock held; 'sync' only guards the field reads/writes.
		private bool Follow(bool isBuy, double m)
		{
			Order o;
			double last, prev;
			lock (sync)
			{
				o = isBuy ? buyOrder : sellOrder;
				last = isBuy ? buyLast : sellLast;
				prev = isBuy ? buyPrev : sellPrev;
			}
			if (o == null)
				return false;

			string stop = null;
			if (o.OrderState == OrderState.Filled || o.OrderState == OrderState.PartFilled
				|| o.OrderState == OrderState.Cancelled || o.OrderState == OrderState.Rejected)
				stop = string.Format("{0} entry {1} @ {2} - stops following", isBuy ? "BUY" : "SELL",
					o.OrderState, o.OrderState == OrderState.Filled || o.OrderState == OrderState.PartFilled ? o.AverageFillPrice : o.LimitPrice);
			else if (o.OrderState != OrderState.Working && o.OrderState != OrderState.Accepted)
				return false;	// submitted / change pending: try on the next update
			else if (!SamePrice(o.LimitPrice, last) && !SamePrice(o.LimitPrice, prev))
				stop = string.Format("{0} entry moved by hand to {1} - stops following the midband", isBuy ? "BUY" : "SELL", o.LimitPrice);

			if (stop != null)
			{
				lock (sync)
				{
					if (isBuy && buyOrder == o) buyOrder = null;
					if (!isBuy && sellOrder == o) sellOrder = null;
				}
				Log2(stop);
				return true;
			}

			double px = EntryPrice(isBuy, m);
			if (SamePrice(px, o.LimitPrice) || SamePrice(px, last))
				return false;
			double from = o.LimitPrice;
			o.LimitPriceChanged = px;
			try
			{
				o.Account.Change(new[] { o });
			}
			catch (Exception e)
			{
				Log2("change failed - " + e.Message);
				return false;
			}
			lock (sync)
			{
				if (isBuy) { buyPrev = last; buyLast = px; }
				else { sellPrev = last; sellLast = px; }
			}
			Log2(string.Format("{0} entry moved {1} -> {2} (midband {3})", isBuy ? "BUY" : "SELL", from, px, m));
			return true;
		}

		private bool SamePrice(double a, double b)
		{
			return Math.Abs(a - b) < TickSize / 2;
		}

		private double EntryPrice(bool isBuy, double m)
		{
			return Instrument.MasterInstrument.RoundToTickSize(m + (isBuy ? 1 : -1) * OffsetTicks * TickSize);
		}

		// THREADING (two freezes and one bracket bug so far - keep these rules):
		//  - the ATM must be started HERE, on the chart's UI thread, like Chart
		//    Trader does it: started from a worker thread NinjaTrader submits the
		//    entry but never places the ATM stop/targets (11/25 08:32 trades)
		//  - no lock is held around CreateOrder / StartAtmStrategy, and the UI
		//    thread never calls TriggerCustomEvent or waits for the indicator
		//    thread: logging and the chart label go through Task.Run(Notify)
		//  - 'sync' is only held for a few field reads/writes, never around a
		//    NinjaTrader call, Print or TriggerCustomEvent
		private void OnChartKeyDown(object sender, KeyEventArgs e)
		{
			if (Keyboard.Modifiers != ModifierKeys.Shift)
				return;
			if (e.Key != Key.B && e.Key != Key.S && e.Key != Key.X)
				return;
			e.Handled = true;

			if (e.Key == Key.X)
			{
				Task.Run(() => CancelEntries());
				return;
			}
			bool isBuy = e.Key == Key.B;
			string side = isBuy ? "BUY" : "SELL";

			string problem = null;
			Account account = null;
			NinjaTrader.NinjaScript.AtmStrategy atm = null;
			int qty = 1;
			ChartTrader ct = ChartControl.OwnerChart != null ? ChartControl.OwnerChart.ChartTrader : null;
			if (ct == null || ct.Account == null)
				problem = side + " not placed - open Chart Trader on this chart and pick an account";
			else if (ct.AtmStrategy == null)
				problem = side + " not placed - select an ATM strategy in Chart Trader (it is <None>)";
			else if (ct.Instrument != null && ct.Instrument.FullName != Instrument.FullName)
				problem = side + " not placed - Chart Trader instrument " + ct.Instrument.FullName + " is not " + Instrument.FullName;
			else
			{
				account = ct.Account;
				atm = ct.AtmStrategy;
				qty = Math.Max(1, ct.Quantity);
			}

			if (problem != null)
				Task.Run(() => Notify(problem));
			else
				PlaceEntry(isBuy, account, atm, qty);
		}

		// chart UI thread - see THREADING above. Messages go out via Task.Run.
		private void PlaceEntry(bool isBuy, Account account, NinjaTrader.NinjaScript.AtmStrategy atm, int qty)
		{
			string side = isBuy ? "BUY" : "SELL";
			Order existing;
			double m;
			lock (sync)
			{
				existing = isBuy ? buyOrder : sellOrder;
				m = mid;
			}
			if (existing != null)
			{
				string msg1 = side + " not placed - one is already working @ " + existing.LimitPrice + " (Shift+X cancels)";
				Task.Run(() => Notify(msg1));
				return;
			}
			if (m <= 0)
			{
				Task.Run(() => Notify(side + " not placed - no midband value yet"));
				return;
			}
			double px = EntryPrice(isBuy, m);
			Order o;
			NinjaTrader.NinjaScript.AtmStrategy started;
			try
			{
				o = account.CreateOrder(Instrument, isBuy ? OrderAction.Buy : OrderAction.Sell, OrderType.Limit,
					OrderEntry.Manual, TimeInForce.Day, qty, px, 0, string.Empty, "Entry",
					NinjaTrader.Core.Globals.MaxDate, null);
				started = NinjaTrader.NinjaScript.AtmStrategy.StartAtmStrategy(atm, o);
			}
			catch (Exception ex)
			{
				string msg2 = side + " failed - " + ex.Message;
				Task.Run(() => Notify(msg2));
				return;
			}
			lock (sync)
			{
				if (isBuy) { buyOrder = o; buyLast = buyPrev = px; }
				else { sellOrder = o; sellLast = sellPrev = px; }
				if (started != null)
					(isBuy ? buyAtms : sellAtms).Add(started);
			}
			string msg3 = string.Format("{0} LIMIT {1} @ {2} (midband {3} {4} {5} ticks) | ATM {6} | {7}{8}", side, qty, px, m,
				isBuy ? "+" : "-", OffsetTicks, atm.DisplayName, account.Name,
				started == null ? " | WARNING: ATM not returned - background close will not work for this trade" : "");
			Task.Run(() => Notify(msg3));
		}

		// worker thread (Task.Run) - see THREADING above
		private void CancelEntries()
		{
			Order b, s;
			lock (sync)
			{
				b = buyOrder;
				s = sellOrder;
				buyOrder = sellOrder = null;
			}
			if (b == null && s == null)
				Log2("nothing to cancel");
			foreach (Order o in new[] { b, s })
				if (o != null && (o.OrderState == OrderState.Working || o.OrderState == OrderState.Accepted
					|| o.OrderState == OrderState.Submitted || o.OrderState == OrderState.ChangePending))
				{
					try
					{
						o.Account.Cancel(new[] { o });
						Log2(string.Format("CANCEL {0} entry @ {1}", o.OrderAction, o.LimitPrice));
					}
					catch (Exception ex)
					{
						Log2("cancel failed - " + ex.Message);
					}
				}
			try { TriggerCustomEvent(x => ShowStatus(), null); } catch { }
		}

		private void ShowStatus()
		{
			string b, s;
			int nb, ns;
			lock (sync)
			{
				b = buyOrder != null ? "BUY limit @ " + buyOrder.LimitPrice + " (following)" : "";
				s = sellOrder != null ? "SELL limit @ " + sellOrder.LimitPrice + " (following)" : "";
				nb = buyAtms.Count;
				ns = sellAtms.Count;
			}
			string working = b + (b != "" && s != "" ? "   " : "") + s;
			string open = (nb > 0 ? "   buys open: " + nb : "") + (ns > 0 ? "   sells open: " + ns : "");
			Draw.TextFixed(this, "MAH_status", "Midband ATM: " + (working == "" ? "no entry" : working) + open
				+ (CloseOnBackgroundFlip ? "   [closes on bg flip]" : "")
				+ "   (Shift+B buy / S sell / X cancel)", TextPosition.TopLeft,
				working == "" && nb + ns == 0 ? Brushes.Gray : Brushes.Yellow, new NinjaTrader.Gui.Tools.SimpleFont("Arial", 13),
				Brushes.Transparent, Brushes.Black, 60);
		}

		#region Properties
		[Range(0, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Offset ticks", Description = "Buy at midband + this many ticks, sell at midband - this many ticks", GroupName = "1. Entry", Order = 0)]
		public int OffsetTicks { get; set; }

		[NinjaScriptProperty]
		[Display(Name = "Close on background flip", Description = "Close buys when the MD background turns red/magenta, sells when it turns green", GroupName = "2. Exit", Order = 0)]
		public bool CloseOnBackgroundFlip { get; set; }

		[NinjaScriptProperty]
		[Display(Name = "Use closed-bar background", Description = "Match the chart: MD background is painted on bar close (false = react intrabar, may flicker)", GroupName = "2. Exit", Order = 1)]
		public bool UseClosedBarBackground { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Midband period", GroupName = "3. MD settings", Order = 0)]
		public int MidbandPeriod { get; set; }

		[Range(0.1, double.MaxValue), NinjaScriptProperty]
		[Display(Name = "Midband offset multiplier", GroupName = "3. MD settings", Order = 1)]
		public double MidbandOffset { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Background Length", GroupName = "3. MD settings", Order = 2)]
		public int BgLength { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Background TrigAvg", GroupName = "3. MD settings", Order = 3)]
		public int BgTrigAvg { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Background Length2", GroupName = "3. MD settings", Order = 4)]
		public int BgLength2 { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Background TrigAvg2", GroupName = "3. MD settings", Order = 5)]
		public int BgTrigAvg2 { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Background Period", GroupName = "3. MD settings", Order = 6)]
		public int BgPeriod { get; set; }

		[Range(0.1, double.MaxValue), NinjaScriptProperty]
		[Display(Name = "Background OffsetMultiplier", GroupName = "3. MD settings", Order = 7)]
		public double BgOffsetMultiplier { get; set; }
		#endregion
	}

	// Factory helpers so MidbandAtmHotkeys can host the compiled MD indicators
	public partial class Indicator : NinjaTrader.Gui.NinjaScript.IndicatorRenderBase
	{
		private mdTBandObf[] cacheMAHTBand;
		private mdBackgroundObf[] cacheMAHBackground;

		public mdTBandObf MAHTBand(ISeries<double> input, int period, double offsetMultiplier)
		{
			if (cacheMAHTBand != null)
				for (int i = 0; i < cacheMAHTBand.Length; i++)
					if (cacheMAHTBand[i] != null && cacheMAHTBand[i].Period == period
						&& cacheMAHTBand[i].OffsetMultiplier == offsetMultiplier && cacheMAHTBand[i].EqualsInput(input))
						return cacheMAHTBand[i];
			mdTBandObf tb = new mdTBandObf();
			tb.Period = period;
			tb.OffsetMultiplier = offsetMultiplier;
			return CacheIndicator<mdTBandObf>(tb, input, ref cacheMAHTBand);
		}

		public mdBackgroundObf MAHBackground(ISeries<double> input, int length, int trigAvg, int length2,
			int trigAvg2, int period, double offsetMultiplier)
		{
			if (cacheMAHBackground != null)
				for (int i = 0; i < cacheMAHBackground.Length; i++)
					if (cacheMAHBackground[i] != null && cacheMAHBackground[i].Length == length
						&& cacheMAHBackground[i].TrigAvg == trigAvg && cacheMAHBackground[i].Length2 == length2
						&& cacheMAHBackground[i].TrigAvg2 == trigAvg2 && cacheMAHBackground[i].Period == period
						&& cacheMAHBackground[i].OffsetMultiplier == offsetMultiplier
						&& cacheMAHBackground[i].EqualsInput(input))
						return cacheMAHBackground[i];
			mdBackgroundObf bg = new mdBackgroundObf();
			bg.Length = length;
			bg.TrigAvg = trigAvg;
			bg.Length2 = length2;
			bg.TrigAvg2 = trigAvg2;
			bg.Period = period;
			bg.OffsetMultiplier = offsetMultiplier;
			// colors from the MD Trend 15010 template (#008000 / #FF0000)
			bg.BullColor = new SolidColorBrush(Color.FromRgb(0x00, 0x80, 0x00));
			bg.BearColor = new SolidColorBrush(Color.FromRgb(0xFF, 0x00, 0x00));
			return CacheIndicator<mdBackgroundObf>(bg, input, ref cacheMAHBackground);
		}
	}
}
